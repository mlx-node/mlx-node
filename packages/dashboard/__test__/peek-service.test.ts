/**
 * Peek sign-in in the Control Panel (`src/onepassword/peek-service.ts`, `peek-types.ts`, the
 * `/api/onepassword/peek/*` routes): which Password book logins may fill a page, search over every login 1Password
 * lists and the fill of what it found, the two switches, the calls sent to MAIN and how its replies are read, a book
 * login 1Password no longer has, the Passkey chip a page that asks for a passkey gives its logins, the route inputs, and
 * the page's copy of the route types. The book is the real
 * `PasswordBookService` over a temp file written by the real serializer; MAIN is a fake that answers with the shapes its
 * coordinator sends, and the 1Password relay one that lists the items given.
 */

import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, expectTypeOf, it, vi } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import { PasswordBookService } from '../src/onepassword/book-service.js';
import { emptyBook, serializeBook } from '../src/onepassword/book.js';
import {
  PeekService,
  peekFillInput,
  peekClearInput,
  peekGuestInput,
  peekMatchInput,
  peekPasskeySeenInput,
  peekSearchInput,
} from '../src/onepassword/peek-service.js';
import * as ServerPeek from '../src/onepassword/peek-types.js';
import {
  isPeekCode,
  readPeekReply,
  type PeekFillInput,
  type PeekOwner,
  type PeekReply,
  type PeekRequest,
  type PeekTarget,
} from '../src/onepassword/peek-types.js';
import type { BookLogin, OnePasswordHelperItem, OnePasswordHelperRequest } from '../src/onepassword/types.js';
import * as PagePeek from '../ui/src/lib/peek-types.js';

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const GITHUB: BookLogin = {
  id: 'pb_0000000a',
  account: 'Personal',
  vaultId: 'v1',
  itemId: 'github',
  title: 'GitHub',
  username: 'octo',
  vault: 'Personal',
  websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
  methods: { password: true, otp: true, passkey: false },
  addedAt: 1,
};

const LINEAR: BookLogin = {
  ...GITHUB,
  id: 'pb_0000000b',
  vaultId: 'v2',
  itemId: 'linear',
  title: 'Linear',
  username: null,
  vault: 'Shared',
  websites: [{ url: 'https://linear.app', autofill: 'exact' }],
  methods: { password: true, otp: false, passkey: false },
};

const LOCAL: BookLogin = {
  ...GITHUB,
  id: 'pb_0000000c',
  itemId: 'local',
  title: 'Local',
  websites: [
    { url: 'http://localhost:3000', autofill: 'exact' },
    { url: 'https://gist.github.com', autofill: 'exact' },
  ],
};

const ROUTER: BookLogin = {
  ...GITHUB,
  id: 'pb_0000000d',
  itemId: 'router',
  title: 'Home router',
  websites: [{ url: 'http://192.168.1.1', autofill: 'anywhere' }],
};

interface Options {
  logins?: BookLogin[];
  settings?: { peek: boolean; agents: boolean };
  accounts?: number;
  /** Absent: MAIN is not there. */
  answer?: ((request: PeekRequest) => unknown) | null;
  /** The book reaches 1Password (the relay control). */
  relay?: boolean;
  /** What 1Password lists, per account; absent, every list fails. */
  items?: Record<string, OnePasswordHelperItem[]>;
  /** The username a `usernames` call reads for each item id; an id not here is not read. */
  names?: Record<string, string | null>;
}

function harness(options: Options = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-peek-service-'));
  dirs.push(dir);
  const storePath = join(dir, 'password-book.json');
  const file = emptyBook();
  file.logins = options.logins ?? [GITHUB, LINEAR, LOCAL, ROUTER];
  file.settings = options.settings ?? { peek: true, agents: false };
  writeFileSync(storePath, serializeBook(file));
  const accounts = Array.from({ length: options.accounts ?? 1 }, (_, i) => ({
    id: i === 0 ? 'Personal' : `Work ${i}`,
    label: 'Personal',
  }));
  const lists: string[] = [];
  const relay = (request: OnePasswordHelperRequest): Promise<unknown> => {
    if (request.op === 'usernames') {
      const names = options.names ?? {};
      const usernames = request.items
        .filter((place) => Object.hasOwn(names, place.itemId))
        .map((place) => ({ ...place, username: names[place.itemId] ?? null }));
      return Promise.resolve({ kind: 'usernames', usernames });
    }
    const items = request.op === 'items' ? options.items?.[request.account] : undefined;
    if (request.op === 'items') lists.push(request.account);
    return Promise.resolve(
      items === undefined ? { kind: 'code', code: 'failed' } : { kind: 'items', items: structuredClone(items) },
    );
  };
  const book = new PasswordBookService({
    storePath,
    control: options.relay === false ? undefined : relay,
    accounts: () => Promise.resolve(accounts),
  });
  const sent: PeekRequest[] = [];
  const answer = options.answer === undefined ? () => ({ kind: 'ok' }) : options.answer;
  const service = new PeekService({
    book,
    control:
      answer === null
        ? undefined
        : (request) => {
            sent.push(structuredClone(request));
            return Promise.resolve().then(() => structuredClone(answer(request)));
          },
  });
  return { book, service, sent, lists, storePath, accounts };
}

function item(over: Partial<OnePasswordHelperItem> = {}): OnePasswordHelperItem {
  return {
    vaultId: 'v1',
    vault: 'Personal',
    itemId: 'github',
    title: 'GitHub',
    category: 'login',
    websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
    username: null,
    ...over,
  };
}

const GITHUB_EU = item({
  itemId: 'github-eu',
  title: 'GitHub EU',
  websites: [{ url: 'https://eu.github.example.org/login', autofill: 'exact' }],
});
const LINEAR_ITEM = item({
  vaultId: 'v2',
  vault: 'Shared',
  itemId: 'linear',
  title: 'Linear',
  websites: [{ url: 'https://linear.app', autofill: 'anywhere' }],
});
const NOTES = item({ itemId: 'notes', title: 'github notes', websites: [] });

function fillInput(over: Partial<PeekFillInput> = {}): PeekFillInput {
  return { guest: 7, frame: 'f1', origin: 'https://github.com', pick: { book: GITHUB.id }, step: 'login', ...over };
}

const filled: PeekReply = { kind: 'filled', filled: ['username', 'password'] };

describe('match', () => {
  it('lists the book logins that match any asked origin, each with the origins it matches', async () => {
    const h = harness();
    const match = await h.service.matchLogins([
      'https://github.com',
      'https://gist.github.com',
      'http://localhost:3000',
      'https://github.com',
    ]);
    expect(match).toEqual({
      enabled: true,
      logins: [
        {
          id: GITHUB.id,
          title: 'GitHub',
          username: 'octo',
          vault: 'Personal',
          methods: { password: true, otp: true, passkey: false },
          origins: ['https://github.com', 'https://gist.github.com'],
          missing: false,
        },
        {
          id: LOCAL.id,
          title: 'Local',
          username: 'octo',
          vault: 'Personal',
          methods: { password: true, otp: true, passkey: false },
          origins: ['https://gist.github.com', 'http://localhost:3000'],
          missing: false,
        },
      ],
    });
    expect((await h.service.matchLogins(['https://linear.app'])).logins.map((login) => login.id)).toEqual([LINEAR.id]);
    // An exact rule needs the same host; plain http on another host never fills; an odd origin matches nothing.
    expect((await h.service.matchLogins(['https://www.linear.app'])).logins).toEqual([]);
    expect((await h.service.matchLogins(['http://192.168.1.1', 'null', 'github.com'])).logins).toEqual([]);
    expect(h.sent).toEqual([]);
  });

  it('is enabled only with MAIN, the 1Password relay, an account, and "Sign in from Peek" on', async () => {
    expect((await harness().service.matchLogins(['https://github.com'])).enabled).toBe(true);
    for (const options of [
      { answer: null },
      { relay: false },
      { accounts: 0 },
      { settings: { peek: false, agents: true } },
    ] satisfies Options[]) {
      const match = await harness(options).service.matchLogins(['https://github.com']);
      expect(match.enabled, JSON.stringify(options)).toBe(false);
      expect(match.logins.map((login) => login.id)).toEqual([GITHUB.id]);
    }
  });
});

describe('fill', () => {
  // Mutation: the person's fill sends no `until`, or one that does not start at the call → the first or last
  // expectation fails.
  it("sends MAIN the book login's place, the frame the sheet showed, the person as owner and the approval's end", async () => {
    vi.useFakeTimers({ now: 1_700_000_000_000, toFake: ['Date'] });
    try {
      const h = harness({ answer: () => filled, settings: { peek: true, agents: true } });
      expect(await h.service.fill(fillInput())).toEqual({ ok: true, filled: ['username', 'password'] });
      expect(h.sent).toEqual([
        {
          op: 'fill',
          guest: 7,
          frame: 'f1',
          origin: 'https://github.com',
          account: 'Personal',
          vaultId: 'v1',
          itemId: 'github',
          title: 'GitHub',
          step: 'login',
          owner: 'person',
          until: 1_700_000_000_000 + ServerPeek.PEEK_APPROVAL_MS,
        },
      ]);
      // An agent card's Fill once names its own end.
      await h.service.fill(fillInput(), 'agent:s1', undefined, 1_700_000_060_000);
      expect(h.sent.at(-1)).toMatchObject({ owner: 'agent:s1', until: 1_700_000_060_000 });
      expect(ServerPeek.PEEK_APPROVAL_MS).toBe(2 * 60_000);
    } finally {
      vi.useRealTimers();
    }
  });

  it('answers off, asking MAIN nothing, when the switch for this owner is off', async () => {
    const person = harness({ settings: { peek: false, agents: true }, answer: () => filled });
    expect(await person.service.fill(fillInput())).toEqual({ ok: false, code: 'off' });
    expect(person.sent).toEqual([]);
    const agent = harness({ settings: { peek: true, agents: false }, answer: () => filled });
    expect(await agent.service.fill(fillInput(), 'agent:s1')).toEqual({ ok: false, code: 'off' });
    expect(agent.sent).toEqual([]);
  });

  it("lets an agent's fill through with Sign in from Peek off, when agents may ask", async () => {
    const h = harness({ settings: { peek: false, agents: true }, answer: () => filled });
    expect(await h.service.fill(fillInput({ step: 'code' }), 'agent:s1')).toEqual({
      ok: true,
      filled: ['username', 'password'],
    });
    expect(h.sent).toMatchObject([{ op: 'fill', owner: 'agent:s1', step: 'code' }]);
  });

  it("sends a code alone for the person's sheet only: an agent's is not-allowed, with MAIN asked nothing", async () => {
    const h = harness({ settings: { peek: true, agents: true }, answer: () => filled });
    for (const owner of ['agent:s1', 'agent:session-2'] as const) {
      expect(await h.service.fill(fillInput({ step: 'code-only' }), owner)).toEqual({ ok: false, code: 'not-allowed' });
    }
    expect(h.sent).toEqual([]);
    await h.service.fill(fillInput({ step: 'code-only' }));
    expect(h.sent).toMatchObject([{ op: 'fill', owner: 'person', step: 'code-only' }]);
    const off = harness({ settings: { peek: false, agents: true }, answer: () => filled });
    expect(await off.service.fill(fillInput({ step: 'code-only' }))).toEqual({ ok: false, code: 'off' });
    expect(off.sent).toEqual([]);
  });

  it("ends as cancelled when its signal aborts: MAIN is not asked, or is told to cancel this owner's fill", async () => {
    const before = harness({ settings: { peek: true, agents: true }, answer: () => filled });
    const gone = new AbortController();
    gone.abort();
    expect(await before.service.fill(fillInput(), 'agent:s1', gone.signal)).toEqual({ ok: false, code: 'cancelled' });
    expect(before.sent).toEqual([]);

    let answerFill: (reply: PeekReply) => void = () => {};
    const sent: PeekRequest[] = [];
    const h = harness({ settings: { peek: true, agents: true } });
    const service = new PeekService({
      book: h.book,
      control: (request) => {
        sent.push(structuredClone(request));
        if (request.op !== 'fill') return Promise.resolve({ kind: 'ok' });
        return new Promise((resolve) => (answerFill = resolve));
      },
    });
    const stop = new AbortController();
    const pending = service.fill(fillInput(), 'agent:s1', stop.signal);
    await vi.waitFor(() => expect(sent).toHaveLength(1));
    stop.abort();
    expect(sent[1]).toEqual({ op: 'cancel-fill', guest: 7, owner: 'agent:s1' });
    answerFill({ kind: 'refused', code: 'cancelled' });
    expect(await pending).toEqual({ ok: false, code: 'cancelled' });
    // Once MAIN answered, a late abort asks nothing more.
    const done = new AbortController();
    const again = service.fill(fillInput(), 'agent:s1', done.signal);
    await vi.waitFor(() => expect(sent).toHaveLength(3));
    answerFill(filled);
    expect(await again).toEqual({ ok: true, filled: ['username', 'password'] });
    done.abort();
    expect(sent).toHaveLength(3);
  });

  it("ends as cancelled, asking MAIN nothing, when its page's Cancel comes while it still reads the book", async () => {
    // A fresh harness's book is cold: its first read is the file, as right after a Control Panel restart.
    const h = harness({ settings: { peek: true, agents: true }, answer: () => filled });
    const person = h.service.fill(fillInput());
    const agent = h.service.fill(fillInput(), 'agent:s1');
    const other = h.service.fill(fillInput({ guest: 8 }));
    await h.service.cancel(7);
    expect(await person).toEqual({ ok: false, code: 'cancelled' });
    expect(await agent).toEqual({ ok: false, code: 'cancelled' });
    // Another page's fill goes on.
    expect(await other).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(h.sent.map((request) => [request.op, 'guest' in request ? request.guest : null])).toEqual([
      ['cancel', 7],
      ['fill', 8],
    ]);
    // A Cancel marks only the fills running when it came: the next one goes to MAIN.
    expect(await h.service.fill(fillInput())).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(h.sent.at(-1)).toMatchObject({ op: 'fill', guest: 7, owner: 'person' });
  });

  // Mutation: Clear leaves the page's fills that still read the book → one goes to MAIN after Clear answered.
  it("ends as cancelled, asking MAIN nothing, when its page's Clear comes while it still reads the book", async () => {
    const h = harness({ settings: { peek: true, agents: true }, answer: () => filled });
    const person = h.service.fill(fillInput());
    const agent = h.service.fill(fillInput(), 'agent:s1');
    const other = h.service.fill(fillInput({ guest: 8 }));
    await h.service.clear(7);
    expect(await person).toEqual({ ok: false, code: 'cancelled' });
    expect(await agent).toEqual({ ok: false, code: 'cancelled' });
    expect(await other).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(h.sent.map((request) => [request.op, 'guest' in request ? request.guest : null])).toEqual([
      ['clear', 7],
      ['fill', 8],
    ]);
  });

  // Mutation: the page's Clear of a fill it cancelled also ends the fills after it → a later fill is stopped.
  it("leaves the page's fills alone on the Clear of a fill MAIN filled before its Cancel came", async () => {
    const h = harness({ answer: () => filled });
    const later = h.service.fill(fillInput());
    await h.service.clearCancelled(7);
    expect(await later).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(h.sent.map((request) => request.op)).toEqual(['clear-cancelled', 'fill']);
  });

  it('answers not-found for a book id not in the book, and for an item pick no search listed, asking MAIN nothing', async () => {
    const h = harness({ answer: () => filled });
    expect(await h.service.fill(fillInput({ pick: { book: 'pb_ffffffff' } }))).toEqual({
      ok: false,
      code: 'not-found',
    });
    expect(await h.service.fill(fillInput({ pick: { account: 'Personal', vaultId: 'v1', itemId: 'github' } }))).toEqual(
      { ok: false, code: 'not-found' },
    );
    expect(h.sent).toEqual([]);
  });

  it('refuses an owner MAIN would not read, asking MAIN nothing', async () => {
    const h = harness({ settings: { peek: true, agents: true }, answer: () => filled });
    for (const owner of ['agent:', `agent:${'s'.repeat(129)}`, 'agent:a\nb', 'someone'] as PeekOwner[]) {
      expect(await h.service.fill(fillInput(), owner)).toEqual({ ok: false, code: 'failed' });
    }
    expect(h.sent).toEqual([]);
  });

  it("passes MAIN's code on, and marks a login 1Password no longer has, until a fill finds it again", async () => {
    let reply: unknown = { kind: 'refused', code: 'not-found' };
    const h = harness({ answer: () => reply });
    const missing = async () => (await h.book.state()).logins.find((login) => login.id === GITHUB.id)?.missing;
    expect(await h.service.fill(fillInput())).toEqual({ ok: false, code: 'not-found' });
    expect(await missing()).toBe(true);
    reply = { kind: 'refused', code: 'not-for-site' };
    expect(await h.service.fill(fillInput())).toEqual({ ok: false, code: 'not-for-site' });
    expect(await missing()).toBe(true);
    reply = filled;
    expect(await h.service.fill(fillInput())).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(await missing()).toBe(false);
    for (const code of ['frame-moved', 'cancelled', 'timed-out', 'no-grant', 'busy'] as const) {
      reply = { kind: 'refused', code };
      expect(await h.service.fill(fillInput())).toEqual({ ok: false, code });
    }
    expect(await missing()).toBe(false);
  });

  it('answers failed for any reply it cannot read, a value-carrying one included, and when MAIN throws', async () => {
    for (const reply of [
      null,
      'filled',
      { kind: 'ok' },
      { kind: 'targets', targets: [] },
      { kind: 'refused', code: 'nope' },
      { kind: 'filled', filled: [] },
      { kind: 'filled', filled: ['username', 'password'], password: 'S3CRET' },
      { kind: 'login-secret', username: 'octo', password: 'S3CRET' },
      { kind: 'code-secret', code: '123456' },
    ]) {
      const h = harness({ answer: () => reply });
      const result = await h.service.fill(fillInput());
      expect(result, JSON.stringify(reply)).toEqual({ ok: false, code: 'failed' });
      expect(JSON.stringify(result)).not.toContain('S3CRET');
    }
    const thrown = harness({
      answer: () => {
        throw new Error('secret-ish');
      },
    });
    expect(await thrown.service.fill(fillInput())).toEqual({ ok: false, code: 'failed' });
  });
});

describe('search all of 1Password', () => {
  const searchHarness = (options: Options = {}) =>
    harness({ answer: () => filled, items: { Personal: [item(), GITHUB_EU, LINEAR_ITEM, NOTES] }, ...options });

  it('finds logins by title or host in any case, the ones that fill the page first, and adds none to the book', async () => {
    const h = searchHarness();
    const before = (await h.book.state()).logins.length;
    expect(await h.service.searchLogins('GIT', 'https://github.com')).toEqual({
      results: [
        {
          account: 'Personal',
          vaultId: 'v1',
          itemId: 'github',
          title: 'GitHub',
          username: null,
          vault: 'Personal',
          savedFor: 'github.com',
          matches: true,
        },
        {
          account: 'Personal',
          vaultId: 'v1',
          itemId: 'github-eu',
          title: 'GitHub EU',
          username: null,
          vault: 'Personal',
          savedFor: 'eu.github.example.org',
          matches: false,
        },
        {
          account: 'Personal',
          vaultId: 'v1',
          itemId: 'notes',
          title: 'github notes',
          username: null,
          vault: 'Personal',
          savedFor: null,
          matches: false,
        },
      ],
    });
    expect((await h.service.searchLogins('linear.app', 'https://github.com')).results.map((one) => one.itemId)).toEqual(
      ['linear'],
    );
    expect((await h.service.searchLogins('nothing like it', 'https://github.com')).results).toEqual([]);
    expect((await h.book.state()).logins).toHaveLength(before);
    expect(h.sent).toEqual([]);
  });

  // Mutation: the search reads titles and hosts only → a login found by its username is missed.
  it('finds logins by a username the book read, in any case, and answers each with its username', async () => {
    const work = item({ itemId: 'ms-work', title: 'Microsoft', websites: [] });
    const home = item({ itemId: 'ms-home', title: 'Microsoft', websites: [] });
    const none = item({ itemId: 'ms-none', title: 'Outlook', websites: [] });
    const h = harness({
      items: { Personal: [work, home, none] },
      names: { 'ms-work': 'Ada@Work.example', 'ms-home': 'ada@home.example', 'ms-none': null },
    });
    expect((await h.service.searchLogins('ADA@WORK', 'https://login.live.com')).results).toEqual([]);
    const shown = (await h.service.searchLogins('o', 'https://login.live.com')).results;
    expect(shown.map((one) => one.username)).toEqual([null, null, null]);
    // What the picker asks once those rows show.
    await h.book.usernames({
      account: 'Personal',
      items: shown.map((one) => ({ vaultId: one.vaultId, itemId: one.itemId })),
    });
    const found = await h.service.searchLogins('ADA@WORK', 'https://login.live.com');
    expect(found.results.map((one) => [one.itemId, one.username])).toEqual([['ms-work', 'Ada@Work.example']]);
    expect(
      (await h.service.searchLogins('microsoft', 'https://login.live.com')).results.map((one) => one.username),
    ).toEqual(['Ada@Work.example', 'ada@home.example']);
    expect((await h.service.searchLogins('outlook', 'https://login.live.com')).results[0]?.username).toBeNull();
    expect(
      (await h.service.searchLogins('home.example', 'https://login.live.com')).results.map((one) => one.itemId),
    ).toEqual(['ms-home']);
  });

  it('lists each account once while its list is fresh, every saved account included', async () => {
    const h = harness({ accounts: 2, items: { Personal: [item()], 'Work 1': [LINEAR_ITEM] } });
    expect(
      (await h.service.searchLogins('i', 'https://linear.app')).results.map((one) => [one.account, one.itemId]),
    ).toEqual([
      ['Work 1', 'linear'],
      ['Personal', 'github'],
    ]);
    await h.service.searchLogins('git', 'https://github.com');
    expect(h.lists).toEqual(['Personal', 'Work 1']);
  });

  it('answers at most PEEK_SEARCH_RESULTS_MAX logins, nothing with Sign in from Peek off, and the code when no list came', async () => {
    const many = Array.from({ length: ServerPeek.PEEK_SEARCH_RESULTS_MAX + 5 }, (_, at) =>
      item({ itemId: `i${at}`, title: `Site ${at}` }),
    );
    expect(
      (await harness({ items: { Personal: many } }).service.searchLogins('site', 'https://github.com')).results,
    ).toHaveLength(ServerPeek.PEEK_SEARCH_RESULTS_MAX);
    const off = harness({ settings: { peek: false, agents: true }, items: { Personal: [item()] } });
    expect(await off.service.searchLogins('git', 'https://github.com')).toEqual({ results: [] });
    expect(off.lists).toEqual([]);
    await expect(harness().service.searchLogins('git', 'https://github.com')).rejects.toMatchObject({
      code: 'E_UNAVAILABLE',
    });
  });

  it("fills a found login that fills the page, once, by the person, with 1Password's title, and keeps no book entry", async () => {
    const h = searchHarness();
    await h.service.searchLogins('git', 'https://github.com');
    const pick = { account: 'Personal', vaultId: 'v1', itemId: 'github' };
    expect(await h.service.fill(fillInput({ pick }))).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(h.sent).toEqual([
      {
        op: 'fill',
        guest: 7,
        frame: 'f1',
        origin: 'https://github.com',
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'github',
        title: 'GitHub',
        step: 'login',
        owner: 'person',
        until: expect.any(Number),
      },
    ]);
    expect((await h.book.state()).logins.filter((login) => login.itemId === 'github')).toHaveLength(1);
  });

  it('refuses before MAIN a pick no list has, one saved for another site, and any agent', async () => {
    const h = searchHarness({ settings: { peek: true, agents: true } });
    const pick = (itemId: string) => ({ account: 'Personal', vaultId: 'v1', itemId });
    expect(await h.service.fill(fillInput({ pick: pick('github') }))).toEqual({ ok: false, code: 'not-found' });
    await h.service.searchLogins('git', 'https://github.com');
    expect(await h.service.fill(fillInput({ pick: pick('gone') }))).toEqual({ ok: false, code: 'not-found' });
    expect(await h.service.fill(fillInput({ pick: { ...pick('github'), account: 'Work' } }))).toEqual({
      ok: false,
      code: 'not-found',
    });
    expect(await h.service.fill(fillInput({ pick: pick('github-eu') }))).toEqual({ ok: false, code: 'not-for-site' });
    expect(await h.service.fill(fillInput({ pick: pick('notes') }))).toEqual({ ok: false, code: 'not-for-site' });
    expect(await h.service.fill(fillInput({ pick: pick('github') }), 'agent:s1')).toEqual({
      ok: false,
      code: 'not-allowed',
    });
    expect(h.sent).toEqual([]);
  });

  // Mutation: `#target` skips the saved check (search pick), or `login()` keeps rows of an account no longer saved
  // (book pick) → that fill reaches MAIN.
  it('fills nothing for a login of an account no longer saved, a book pick or a found one, asking MAIN nothing', async () => {
    const h = searchHarness({ answer: () => filled });
    await h.service.searchLogins('git', 'https://github.com');
    // Removed from the accounts, and its book rows and kept list not dropped yet.
    h.accounts.splice(0);
    const found = { account: 'Personal', vaultId: 'v1', itemId: 'github' };
    expect(await h.service.fill(fillInput({ pick: found }))).toEqual({ ok: false, code: 'not-found' });
    expect(await h.service.fill(fillInput())).toEqual({ ok: false, code: 'not-found' });
    expect(h.sent).toEqual([]);
  });

  it('marks no book login missing when MAIN cannot find a found login', async () => {
    const h = searchHarness({ answer: () => ({ kind: 'refused', code: 'not-found' }) });
    await h.service.searchLogins('git', 'https://github.com');
    const pick = { account: 'Personal', vaultId: 'v1', itemId: 'github' };
    expect(await h.service.fill(fillInput({ pick }))).toEqual({ ok: false, code: 'not-found' });
    expect((await h.book.state()).logins.some((login) => login.missing)).toBe(false);
  });
});

describe('cancel, clear and targets', () => {
  it('send exactly their request', async () => {
    const h = harness();
    await h.service.cancel(7);
    await h.service.clear(8);
    await h.service.openOnePassword();
    await h.service.dropGrant('agent:s1');
    expect(h.sent).toEqual([
      { op: 'cancel', guest: 7 },
      { op: 'clear', guest: 8 },
      { op: 'open-1password' },
      { op: 'drop-grant', owner: 'agent:s1' },
    ]);
  });

  it("read MAIN's targets, and answer none for anything else", async () => {
    const target: PeekTarget = {
      guest: 7,
      title: 'Sign in to GitHub',
      mainOrigin: 'https://github.com',
      focusedAt: 5,
      forms: [
        { frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'login', top: true, getForm: false },
      ],
      grant: {
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'github',
        title: 'GitHub',
        site: 'github.com',
        until: 120_005,
        codeDone: false,
        owner: 'person',
      },
      httpLogin: false,
    };
    let reply: unknown = { kind: 'targets', targets: [target] };
    const h = harness({ answer: () => reply });
    expect(await h.service.targets()).toEqual([target]);
    expect(h.sent).toEqual([{ op: 'targets' }]);
    reply = { kind: 'ok' };
    expect(await h.service.targets()).toEqual([]);
    reply = { kind: 'targets', targets: [{ ...target, grant: { ...target.grant, owner: 'someone' } }] };
    expect(await h.service.targets()).toEqual([]);
  });

  it('answer 503 without MAIN; match does not', async () => {
    const h = harness({ answer: null });
    for (const run of [
      () => h.service.fill(fillInput()),
      () => h.service.cancel(7),
      () => h.service.clear(7),
      () => h.service.targets(),
      () => h.service.openOnePassword(),
    ]) {
      await expect(run()).rejects.toMatchObject({ code: 'E_UNAVAILABLE' });
    }
    expect((await h.service.matchLogins(['https://github.com'])).enabled).toBe(false);
  });
});

describe("reading MAIN's reply", () => {
  it('takes each kind with exactly its keys, and nothing that carries a value', () => {
    const target: PeekTarget = {
      guest: 1,
      title: '',
      mainOrigin: null,
      focusedAt: 0,
      forms: [],
      grant: null,
      httpLogin: true,
    };
    const good: PeekReply[] = [
      { kind: 'ok' },
      { kind: 'refused', code: 'not-for-site' },
      { kind: 'refused', code: 'cancelled' },
      { kind: 'filled', filled: ['one-time code'] },
      { kind: 'filled', filled: ['username', 'password', 'one-time code'] },
      { kind: 'targets', targets: [] },
      { kind: 'targets', targets: [target, { ...target, guest: 2, mainOrigin: 'https://a.test' }] },
      {
        kind: 'targets',
        targets: [
          {
            ...target,
            forms: [
              { frame: 'f1', origin: 'https://a.test', host: 'a.test', kind: 'login', top: true, getForm: false },
              { frame: 'f1', origin: 'https://a.test', host: 'a.test', kind: 'signup', top: true, getForm: true },
            ],
          },
        ],
      },
    ];
    for (const reply of good) expect(readPeekReply(structuredClone(reply))).toEqual(reply);
    const form = { frame: 'f1', origin: 'https://a.test', host: 'a.test', kind: 'login', top: true, getForm: false };
    const { getForm: _get, ...withoutGetForm } = form;
    const { httpLogin: _http, ...withoutHttpLogin } = target;
    for (const bad of [
      null,
      [],
      'ok',
      { kind: 'ok', extra: 1 },
      { kind: 'refused' },
      { kind: 'refused', code: 'toString' },
      { kind: 'filled', filled: ['password', 'password'] },
      { kind: 'filled', filled: ['password', 'S3CRET'] },
      { kind: 'filled', filled: 'password' },
      { kind: 'login-secret', username: null, password: 'S3CRET' },
      { kind: 'code-secret', code: '123456' },
      { kind: 'targets', targets: [{ ...target, guest: 0 }] },
      { kind: 'targets', targets: [{ ...target, extra: 1 }] },
      { kind: 'targets', targets: [{ ...target, httpLogin: 'yes' }] },
      { kind: 'targets', targets: [{ ...withoutHttpLogin, extra: false }] },
      { kind: 'targets', targets: [{ ...target, forms: [{ ...form, kind: 'card' }] }] },
      { kind: 'targets', targets: [{ ...target, forms: [{ ...form, value: 'S3CRET' }] }] },
      { kind: 'targets', targets: [{ ...target, forms: [withoutGetForm] }] },
      { kind: 'targets', targets: [{ ...target, forms: [{ ...form, getForm: true }] }] },
      { kind: 'targets', targets: [{ ...target, forms: [{ ...form, getForm: 'get' }] }] },
      { kind: 'targets', targets: [{ ...target, forms: Array.from({ length: 65 }, () => form) }] },
      { kind: 'targets', targets: [{ ...target, grant: { codeDone: false } }] },
      { kind: 'targets', targets: [{ ...target, title: 't'.repeat(257) }] },
    ]) {
      expect(readPeekReply(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

describe('a page that asks for a passkey', () => {
  const passkeys = async (book: PasswordBookService): Promise<Record<string, boolean>> =>
    Object.fromEntries((await book.state()).logins.map((login) => [login.title, login.methods.passkey]));

  it('gives the Passkey method to each book login the site matcher fills there, and keeps the rest', async () => {
    const h = harness();
    await h.service.passkeySeen('https://github.com');
    expect(await passkeys(h.book)).toEqual({ GitHub: true, Linear: false, Local: false, 'Home router': false });
    // `anywhere` covers the subdomain; an `exact` rule covers only its own origin.
    await h.service.passkeySeen('https://gist.github.com');
    expect(await passkeys(h.book)).toEqual({ GitHub: true, Linear: false, Local: true, 'Home router': false });
    await h.service.passkeySeen('https://app.linear.app');
    expect((await passkeys(h.book)).Linear).toBe(false);
    await h.service.passkeySeen('https://linear.app');
    expect((await passkeys(h.book)).Linear).toBe(true);
    // In the file, with the other methods as they were; MAIN is not asked.
    const reloaded = new PasswordBookService({
      storePath: h.storePath,
      control: undefined,
      accounts: () => Promise.resolve(h.accounts),
    });
    expect(await passkeys(reloaded)).toEqual({ GitHub: true, Linear: true, Local: true, 'Home router': false });
    const github = (await reloaded.state()).logins.find((login) => login.id === GITHUB.id);
    expect(github?.methods).toEqual({ password: true, otp: true, passkey: true });
    expect(h.sent).toEqual([]);
  });

  it('gives nothing for a site no login fills, a plain http one, or a non-origin', async () => {
    const h = harness();
    for (const origin of ['https://example.com', 'http://github.com', 'http://192.168.1.1', 'github.com', 'null']) {
      await h.service.passkeySeen(origin);
    }
    expect(Object.values(await passkeys(h.book))).toEqual([false, false, false, false]);
  });

  it('on loopback matches the exact origin only', async () => {
    const h = harness();
    await h.service.passkeySeen('http://localhost:3001');
    expect((await passkeys(h.book)).Local).toBe(false);
    await h.service.passkeySeen('http://localhost:3000');
    expect((await passkeys(h.book)).Local).toBe(true);
  });

  it('writes the book only when a login gains it', async () => {
    const h = harness();
    expect(await h.book.markPasskey('https://example.com')).toBe(0);
    expect(await h.book.markPasskey('https://github.com')).toBe(1);
    expect(await h.book.markPasskey('https://github.com')).toBe(0);
    expect(await h.book.markPasskey('https://gist.github.com')).toBe(1);
  });
});

describe('the route inputs', () => {
  it('passkey-seen takes exactly one origin of at most 2048 characters', () => {
    expect(peekPasskeySeenInput({ origin: 'https://github.com' })).toBe('https://github.com');
    expect(peekPasskeySeenInput({ origin: 'x'.repeat(2048) })).toBe('x'.repeat(2048));
    for (const bad of [
      null,
      [],
      {},
      'https://github.com',
      { origin: '' },
      { origin: 'x'.repeat(2049) },
      { origin: 1 },
      { origins: ['https://github.com'] },
      { origin: 'https://github.com', guest: 7 },
    ]) {
      expect(() => peekPasskeySeenInput(bad), JSON.stringify(bad)).toThrow(
        expect.objectContaining({ code: 'E_BAD_REQUEST' }),
      );
    }
  });

  it('match takes 1 to 16 origins of at most 2048 characters, and nothing else', () => {
    expect(peekMatchInput({ origins: ['https://github.com'] })).toEqual(['https://github.com']);
    const sixteen = Array.from({ length: 16 }, (_, i) => `https://${i}.test`);
    expect(peekMatchInput({ origins: sixteen })).toEqual(sixteen);
    for (const bad of [
      null,
      [],
      {},
      { origins: [] },
      { origins: [...sixteen, 'https://x.test'] },
      { origins: [''] },
      { origins: ['x'.repeat(2049)] },
      { origins: [1] },
      { origins: ['https://a.test'], extra: 1 },
    ]) {
      expect(() => peekMatchInput(bad), JSON.stringify(bad)).toThrow(
        expect.objectContaining({ code: 'E_BAD_REQUEST' }),
      );
    }
  });

  it('fill takes a page, a frame, its origin, a pick and a step within the bounds MAIN reads', () => {
    expect(peekFillInput(fillInput())).toEqual(fillInput());
    const item = fillInput({ pick: { account: 'Personal', vaultId: 'v1', itemId: 'github' }, step: 'code' });
    expect(peekFillInput(item)).toEqual(item);
    expect(peekFillInput(fillInput({ step: 'code-only' }))).toEqual(fillInput({ step: 'code-only' }));
    expect(peekFillInput(fillInput({ frame: 'f'.repeat(64), origin: 'x'.repeat(2048) }))).toMatchObject({
      frame: 'f'.repeat(64),
    });
    for (const bad of [
      null,
      { ...fillInput(), extra: 1 },
      { ...fillInput(), owner: 'agent:s1' },
      fillInput({ guest: 0 }),
      fillInput({ guest: 1.5 }),
      fillInput({ frame: '' }),
      fillInput({ frame: 'f'.repeat(65) }),
      fillInput({ origin: '' }),
      fillInput({ origin: 'x'.repeat(2049) }),
      fillInput({ origin: 'https://a.test\n' }),
      fillInput({ step: 'new-password' as 'login' }),
      fillInput({ pick: { book: 'github' } }),
      fillInput({ pick: { book: GITHUB.id, account: 'Personal' } as unknown as { book: string } }),
      fillInput({ pick: { account: 'Personal', vaultId: 'v1' } as unknown as { book: string } }),
      fillInput({ pick: { account: ' Personal', vaultId: 'v1', itemId: 'github' } }),
      fillInput({ pick: { account: 'Personal', vaultId: 'v1', itemId: 'i'.repeat(129) } }),
      { guest: 7, frame: 'f1', origin: 'https://a.test', step: 'login' },
    ]) {
      expect(() => peekFillInput(bad), JSON.stringify(bad)).toThrow(expect.objectContaining({ code: 'E_BAD_REQUEST' }));
    }
  });

  it('search takes exactly a query of 1 to 128 characters past its spaces and an origin', () => {
    const query = (pairs: Array<[string, string]>) => new URLSearchParams(pairs);
    expect(
      peekSearchInput(
        query([
          ['q', ' git '],
          ['origin', 'https://github.com'],
        ]),
      ),
    ).toEqual({
      query: 'git',
      origin: 'https://github.com',
    });
    const longest = 'q'.repeat(ServerPeek.PEEK_SEARCH_QUERY_MAX);
    expect(
      peekSearchInput(
        query([
          ['origin', 'https://github.com'],
          ['q', longest],
        ]),
      ).query,
    ).toBe(longest);
    for (const bad of [
      [['q', 'git']],
      [['origin', 'https://github.com']],
      [
        ['q', '   '],
        ['origin', 'https://github.com'],
      ],
      [
        ['q', `${longest}q`],
        ['origin', 'https://github.com'],
      ],
      [
        ['q', 'git'],
        ['origin', ''],
      ],
      [
        ['q', 'git'],
        ['origin', 'o'.repeat(ServerPeek.PEEK_ORIGIN_MAX + 1)],
      ],
      [
        ['q', 'git'],
        ['q', 'hub'],
        ['origin', 'https://github.com'],
      ],
      [
        ['q', 'git'],
        ['origin', 'https://github.com'],
        ['kind', 'logins'],
      ],
    ] as Array<Array<[string, string]>>) {
      expect(() => peekSearchInput(query(bad)), JSON.stringify(bad)).toThrow(
        expect.objectContaining({ code: 'E_BAD_REQUEST' }),
      );
    }
  });

  it('cancel and clear take exactly a page; clear also the Clear of a fill the page cancelled', () => {
    expect(peekGuestInput({ guest: 7 })).toBe(7);
    for (const bad of [null, {}, { guest: 0 }, { guest: '7' }, { guest: 7, extra: 1 }]) {
      expect(() => peekGuestInput(bad), JSON.stringify(bad)).toThrow(
        expect.objectContaining({ code: 'E_BAD_REQUEST' }),
      );
    }
    expect(peekClearInput({ guest: 7 })).toEqual({ guest: 7, cancelled: false });
    expect(peekClearInput({ guest: 7, cancelled: true })).toEqual({ guest: 7, cancelled: true });
    for (const bad of [{ guest: 7, cancelled: false }, { guest: 7, cancelled: 'yes' }, { cancelled: true }]) {
      expect(() => peekClearInput(bad), JSON.stringify(bad)).toThrow(
        expect.objectContaining({ code: 'E_BAD_REQUEST' }),
      );
    }
  });
});

describe('the routes', () => {
  it('serve match, fill, cancel and clear through the route table, and answer 503 without the service', async () => {
    const h = harness({ answer: (request) => (request.op === 'fill' ? filled : { kind: 'ok' }) });
    const ctx = { peek: h.service } as unknown as MainApiContext;
    const call = (path: string, body: unknown) =>
      dispatchMain(ctx, { method: 'POST', pathname: path, query: new URLSearchParams(), body });
    expect(await call('/api/onepassword/peek/match', { origins: ['https://github.com'] })).toMatchObject({
      ok: true,
      body: { enabled: true, logins: [{ id: GITHUB.id }] },
    });
    expect(await call('/api/onepassword/peek/fill', fillInput())).toMatchObject({
      ok: true,
      body: { ok: true, filled: ['username', 'password'] },
    });
    expect(await call('/api/onepassword/peek/cancel', { guest: 7 })).toMatchObject({ ok: true, body: {} });
    expect(await call('/api/onepassword/peek/clear', { guest: 7 })).toMatchObject({ ok: true, body: {} });
    expect(await call('/api/onepassword/peek/clear', { guest: 7, cancelled: true })).toMatchObject({
      ok: true,
      body: {},
    });
    expect(await call('/api/onepassword/peek/fill', { ...fillInput(), owner: 'agent:s1' })).toMatchObject({
      status: 400,
    });
    expect(h.sent.map((request) => request.op)).toEqual(['fill', 'cancel', 'clear', 'clear-cancelled']);
    expect(h.sent[0]).toMatchObject({ owner: 'person' });
    const bare = {} as unknown as MainApiContext;
    const none = await dispatchMain(bare, {
      method: 'POST',
      pathname: '/api/onepassword/peek/cancel',
      query: new URLSearchParams(),
      body: { guest: 7 },
    });
    expect(none).toMatchObject({ ok: false, code: 'E_UNAVAILABLE' });
  });

  it('serve search and Open in 1Password', async () => {
    const h = harness({ items: { Personal: [item()] } });
    const ctx = { peek: h.service } as unknown as MainApiContext;
    const search = await dispatchMain(ctx, {
      method: 'GET',
      pathname: '/api/onepassword/peek/search',
      query: new URLSearchParams({ q: 'git', origin: 'https://github.com' }),
      body: undefined,
    });
    expect(search).toMatchObject({ ok: true, body: { results: [{ itemId: 'github', matches: true }] } });
    const open = (body: unknown) =>
      dispatchMain(ctx, {
        method: 'POST',
        pathname: '/api/onepassword/peek/open-1password',
        query: new URLSearchParams(),
        body,
      });
    expect(await open({})).toMatchObject({ ok: true, body: {} });
    expect(await open({ itemId: 'github' })).toMatchObject({ status: 400 });
    expect(h.sent).toEqual([{ op: 'open-1password' }]);
  });

  it('serve passkey-seen, which marks the book and asks MAIN nothing', async () => {
    const h = harness();
    const ctx = { peek: h.service } as unknown as MainApiContext;
    const seen = (body: unknown) =>
      dispatchMain(ctx, {
        method: 'POST',
        pathname: '/api/onepassword/peek/passkey-seen',
        query: new URLSearchParams(),
        body,
      });
    expect(await seen({ origin: 'https://linear.app' })).toMatchObject({ ok: true, body: {} });
    expect(await seen({ origin: 'https://linear.app', op: 'get' })).toMatchObject({ status: 400 });
    expect((await h.book.state()).logins.filter((login) => login.methods.passkey).map((login) => login.id)).toEqual([
      LINEAR.id,
    ]);
    expect(h.sent).toEqual([]);
    const none = await dispatchMain({} as unknown as MainApiContext, {
      method: 'POST',
      pathname: '/api/onepassword/peek/passkey-seen',
      query: new URLSearchParams(),
      body: { origin: 'https://linear.app' },
    });
    expect(none).toMatchObject({ ok: false, code: 'E_UNAVAILABLE' });
  });
});

describe("the page's copy of the route types", () => {
  it('has the same types and limits as the server', () => {
    expectTypeOf<PagePeek.PeekMatch>().toEqualTypeOf<ServerPeek.PeekMatch>();
    expectTypeOf<PagePeek.PeekLogin>().toEqualTypeOf<ServerPeek.PeekLogin>();
    expectTypeOf<PagePeek.PeekPick>().toEqualTypeOf<ServerPeek.PeekPick>();
    expectTypeOf<PagePeek.PeekFillInput>().toEqualTypeOf<ServerPeek.PeekFillInput>();
    expectTypeOf<PagePeek.PeekFillResult>().toEqualTypeOf<ServerPeek.PeekFillResult>();
    expectTypeOf<PagePeek.PeekCode>().toEqualTypeOf<ServerPeek.PeekCode>();
    expectTypeOf<PagePeek.PeekStep>().toEqualTypeOf<ServerPeek.PeekStep>();
    expectTypeOf<PagePeek.FilledPart>().toEqualTypeOf<ServerPeek.FilledPart>();
    expectTypeOf<PagePeek.PeekForm>().toEqualTypeOf<ServerPeek.PeekForm>();
    expectTypeOf<PagePeek.PeekSearch>().toEqualTypeOf<ServerPeek.PeekSearch>();
    expectTypeOf<PagePeek.PeekSearchResult>().toEqualTypeOf<ServerPeek.PeekSearchResult>();
    expectTypeOf<PagePeek.PeekPasskeySeenInput>().toEqualTypeOf<ServerPeek.PeekPasskeySeenInput>();
    expect(PagePeek.PEEK_SEARCH_QUERY_MAX).toBe(ServerPeek.PEEK_SEARCH_QUERY_MAX);
    expect(PagePeek.PEEK_SEARCH_RESULTS_MAX).toBe(ServerPeek.PEEK_SEARCH_RESULTS_MAX);
    expect(PagePeek.PEEK_MATCH_ORIGINS_MAX).toBe(ServerPeek.PEEK_MATCH_ORIGINS_MAX);
    expect(PagePeek.PEEK_ORIGIN_MAX).toBe(ServerPeek.PEEK_ORIGIN_MAX);
    expect(PagePeek.PEEK_FRAME_KEY_MAX).toBe(ServerPeek.PEEK_FRAME_KEY_MAX);
    for (const code of ['not-for-site', 'off', 'cancelled', 'no-grant', 'nope', 'toString', '']) {
      expect(PagePeek.isPeekCode(code), code).toBe(isPeekCode(code));
    }
  });
});
