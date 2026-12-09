/**
 * Save in the Control Panel (`src/onepassword/peek-service.ts`, `book-service.ts`, the save routes): what is offered for
 * the login MAIN holds, Save, Update, Make, Not now and Never, the capture switch MAIN follows, the never-save list and
 * the logins a save puts in the book, the route inputs, how MAIN's save replies are read, and the page's copy of the
 * route types. The book is the real `PasswordBookService` over a temp file; MAIN is a fake that answers with the shapes
 * its coordinator sends. No reply and no book file holds a password.
 */

import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, expectTypeOf, it } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import { PasswordBookService, PERSONAL_VAULT_LABEL } from '../src/onepassword/book-service.js';
import { emptyBook, NEVER_SAVE_MAX, serializeBook } from '../src/onepassword/book.js';
import {
  BOOK_WRITE_RETRY_MS,
  BOOK_WRITE_TRIES,
  neverSaveSite,
  PeekService,
  peekGuestInput,
  peekHoldInput,
  peekMakeInput,
  peekSaveInput,
  peekUpdateInput,
} from '../src/onepassword/peek-service.js';
import * as ServerPeek from '../src/onepassword/peek-types.js';
import {
  PASSWORD_UPDATE_ENABLED,
  readPeekReply,
  type PeekHeld,
  type PeekKept,
  type PeekReply,
  type PeekRequest,
  type PeekSaved,
} from '../src/onepassword/peek-types.js';
import type { BookLogin, OnePasswordHelperItem, OnePasswordHelperRequest } from '../src/onepassword/types.js';
import * as PagePeek from '../ui/src/lib/peek-types.js';

const SECRET = 'S3CRET-typed-1c0d';

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) {
    chmodSync(dir, 0o700);
    rmSync(dir, { recursive: true, force: true });
  }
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

const HELD: PeekHeld = { origin: 'https://github.com', host: 'github.com', username: 'new-octo', until: 9_000 };

const SAVED: PeekSaved = {
  vaultId: 'v1',
  itemId: 'new1',
  vault: 'Personal',
  title: 'github.com',
  username: 'new-octo',
  url: 'https://github.com',
};

interface Options {
  logins?: BookLogin[];
  neverSave?: string[];
  settings?: { peek: boolean; agents: boolean };
  accounts?: number;
  typed?: PeekHeld | null;
  /** MAIN's answer to each call but `typed`; absent, MAIN is not there. */
  answer?: ((request: PeekRequest) => unknown) | null;
  items?: Record<string, OnePasswordHelperItem[]>;
  passwordUpdate?: boolean;
  /** The wait before a failed book write is tried again. */
  sleep?: (ms: number) => Promise<void>;
}

function harness(options: Options = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-peek-save-'));
  dirs.push(dir);
  const storePath = join(dir, 'password-book.json');
  const file = emptyBook();
  file.logins = options.logins ?? [GITHUB];
  file.neverSave = options.neverSave ?? [];
  file.settings = options.settings ?? { peek: true, agents: false };
  writeFileSync(storePath, serializeBook(file));
  let accounts = Array.from({ length: options.accounts ?? 1 }, (_, i) => ({
    id: i === 0 ? 'Personal' : `Work ${i}`,
    label: 'Personal',
  }));
  const relay = (request: OnePasswordHelperRequest): Promise<unknown> => {
    const items = request.op === 'items' ? options.items?.[request.account] : undefined;
    return Promise.resolve(
      items === undefined ? { kind: 'code', code: 'failed' } : { kind: 'items', items: structuredClone(items) },
    );
  };
  const book = new PasswordBookService({ storePath, control: relay, accounts: () => Promise.resolve(accounts) });
  const sent: PeekRequest[] = [];
  /** Each login the service told MAIN the book took, with the book file as it was then. */
  const kept: Array<{ place: PeekKept; file: string }> = [];
  const typed = options.typed === undefined ? HELD : options.typed;
  const answer = options.answer === undefined ? () => ({ kind: 'ok' }) : options.answer;
  const service = new PeekService({
    book,
    control:
      answer === null
        ? undefined
        : (request) => {
            sent.push(structuredClone(request));
            const reply: unknown = request.op === 'typed' ? { kind: 'typed', typed } : answer(request);
            return Promise.resolve().then(() => structuredClone(reply));
          },
    ...(options.passwordUpdate === undefined ? {} : { passwordUpdate: options.passwordUpdate }),
    ...(options.sleep === undefined ? {} : { sleep: options.sleep }),
    kept: (place) => kept.push({ place: structuredClone(place), file: readFileSync(storePath, 'utf8') }),
  });
  return {
    book,
    service,
    sent,
    kept,
    storePath,
    /** Writes to the book fail until `writable()`: the folder takes no new file. */
    readOnly: (): void => chmodSync(dir, 0o500),
    writable: (): void => chmodSync(dir, 0o700),
    fileText: () => readFileSync(storePath, 'utf8'),
    dropAccounts(): void {
      accounts = [];
    },
  };
}

const item = (over: Partial<OnePasswordHelperItem>): OnePasswordHelperItem => ({
  vaultId: 'v1',
  vault: 'Personal',
  itemId: 'github',
  title: 'GitHub',
  category: 'login',
  websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
  username: null,
  ...over,
});

const ops = (sent: PeekRequest[]) => sent.map((request) => request.op);

describe('offer', () => {
  it('offers Save of what MAIN holds to each account personal vault, asking 1Password nothing', async () => {
    const h = harness({ accounts: 2 });
    expect(await h.service.offer(7)).toEqual({
      kind: 'save',
      username: 'new-octo',
      vaults: [
        { account: 'Personal', vaultId: null, label: PERSONAL_VAULT_LABEL },
        { account: 'Work 1', vaultId: null, label: PERSONAL_VAULT_LABEL },
      ],
    });
    expect(h.sent).toEqual([{ op: 'typed', guest: 7 }]);
  });

  it('adds the vaults the last item list named, once each, past one titled like the personal vault', async () => {
    const h = harness({
      items: {
        Personal: [
          item({}),
          item({ itemId: 'b' }),
          item({ vaultId: 'v2', vault: 'Shared' }),
          item({ vaultId: 'v3', vault: 'Team', category: 'login' }),
        ],
      },
    });
    await h.book.candidates('logins');
    const offer = await h.service.offer(7);
    expect(offer).toEqual({
      kind: 'save',
      username: 'new-octo',
      vaults: [
        { account: 'Personal', vaultId: null, label: 'Personal' },
        { account: 'Personal', vaultId: 'v2', label: 'Shared' },
        { account: 'Personal', vaultId: 'v3', label: 'Team' },
      ],
    });
  });

  it('offers nothing with Sign in from Peek off or no account, asking MAIN nothing', async () => {
    const off = harness({ settings: { peek: false, agents: true } });
    expect(await off.service.offer(7)).toEqual({ kind: 'none' });
    const none = harness({ accounts: 0 });
    expect(await none.service.offer(7)).toEqual({ kind: 'none' });
    expect([...off.sent, ...none.sent]).toEqual([]);
  });

  it('offers nothing when MAIN holds nothing or answers what it cannot read, or for a never-save site', async () => {
    for (const h of [
      harness({ typed: null }),
      harness({ typed: { ...HELD, password: SECRET } as PeekHeld }),
      harness({ neverSave: ['github.com'] }),
      harness({
        typed: { ...HELD, origin: 'http://localhost:3000', host: 'localhost' },
        neverSave: ['http://localhost:3000'],
      }),
      harness({ typed: { ...HELD, origin: 'http://github.com' } }),
    ]) {
      expect(await h.service.offer(7)).toEqual({ kind: 'none' });
    }
  });

  it('offers nothing for a book login of the site with the same username while Update is off', async () => {
    expect(PASSWORD_UPDATE_ENABLED).toBe(false);
    const h = harness({ typed: { ...HELD, username: 'octo' } });
    expect(await h.service.offer(7)).toEqual({ kind: 'none' });
  });

  it('with Update on, offers Update of that login, unless it has a passkey', async () => {
    const h = harness({ typed: { ...HELD, username: 'octo' }, passwordUpdate: true });
    expect(await h.service.offer(7)).toEqual({ kind: 'update', book: GITHUB.id, title: 'GitHub' });
    const passkey = harness({
      logins: [{ ...GITHUB, methods: { ...GITHUB.methods, passkey: true } }],
      typed: { ...HELD, username: 'octo' },
      passwordUpdate: true,
    });
    expect(await passkey.service.offer(7)).toEqual({ kind: 'none' });
    const other = harness({ typed: { ...HELD, username: null }, passwordUpdate: true });
    expect((await other.service.offer(7)).kind).toBe('save');
  });
});

describe('save', () => {
  it('asks MAIN to save the held login and puts it in the book, with no password anywhere', async () => {
    const h = harness({ answer: () => ({ kind: 'saved', saved: SAVED }) });
    expect(await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: HELD.until })).toEqual({
      ok: true,
      vault: 'Personal',
      inBook: true,
    });
    expect(h.sent).toEqual([{ op: 'save', guest: 7, account: 'Personal', vaultId: null, until: HELD.until }]);
    const added = (await h.book.state()).logins.find((login) => login.itemId === 'new1');
    expect(added).toMatchObject({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'new1',
      title: 'github.com',
      username: 'new-octo',
      vault: 'Personal',
      websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
      methods: { password: true, otp: false, passkey: false },
      missing: false,
    });
    expect(h.fileText()).not.toContain('S3CRET');
  });

  it('refreshes the book entry of an item saved again, keeping its id and methods', async () => {
    const h = harness({
      answer: () => ({ kind: 'saved', saved: { ...SAVED, itemId: 'github', username: 'octo', title: 'GitHub 2' } }),
    });
    await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: HELD.until });
    const { logins } = await h.book.state();
    expect(logins).toHaveLength(1);
    expect(logins[0]).toMatchObject({ id: GITHUB.id, title: 'GitHub 2', methods: { otp: true }, addedAt: 1 });
  });

  it("passes MAIN's code on, and answers failed for a reply it cannot read, adding nothing", async () => {
    for (const [reply, code] of [
      [{ kind: 'refused', code: 'timed-out' }, 'timed-out'],
      [{ kind: 'saved', saved: { ...SAVED, password: SECRET } }, 'failed'],
      [{ kind: 'login-secret', username: null, password: SECRET }, 'failed'],
      [{ kind: 'ok' }, 'failed'],
    ] as const) {
      const h = harness({ answer: () => reply });
      expect(await h.service.save({ guest: 7, account: 'Personal', vaultId: 'v2', until: 1 })).toEqual({
        ok: false,
        code,
      });
      expect((await h.book.state()).logins).toHaveLength(1);
      expect(h.fileText()).not.toContain('S3CRET');
    }
  });

  it('answers off with Sign in from Peek off and not-found for an account not saved, asking MAIN nothing', async () => {
    const off = harness({ settings: { peek: false, agents: false } });
    expect(await off.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 })).toEqual({
      ok: false,
      code: 'off',
    });
    const h = harness();
    expect(await h.service.save({ guest: 7, account: 'Work', vaultId: null, until: 1 })).toEqual({
      ok: false,
      code: 'not-found',
    });
    expect([...off.sent, ...h.sent]).toEqual([]);
  });

  it('keeps no book entry for an account removed while MAIN saved, says where 1Password saved it, and that the book did not take it', async () => {
    let drop = (): void => {};
    const h = harness({
      answer: () => {
        drop();
        return { kind: 'saved', saved: SAVED };
      },
    });
    drop = () => h.dropAccounts();
    expect(await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 })).toEqual({
      ok: true,
      vault: 'Personal',
      inBook: false,
    });
    expect((await h.book.state()).logins.map((login) => login.itemId)).toEqual(['github']);
  });

  it('says the book did not take a login saved past a full book, for a save and a make', async () => {
    const logins = Array.from({ length: 500 }, (_, i) => ({
      ...GITHUB,
      id: `pb_${i.toString(16).padStart(8, '0')}`,
      itemId: `i${i}`,
    }));
    const saved = harness({ logins, answer: () => ({ kind: 'saved', saved: SAVED }) });
    expect(await saved.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 })).toEqual({
      ok: true,
      vault: 'Personal',
      inBook: false,
    });
    const made = harness({ logins, answer: () => ({ kind: 'made', saved: SAVED, code: null }) });
    const input = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null };
    expect(await made.service.make(input)).toEqual({ ok: true, vault: 'Personal', inBook: false, filled: true });
  });
});

describe('a save, update or make whose reply the Control Panel lost', () => {
  const make = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null };

  it('fails E_UNAVAILABLE, never as a refusal that says nothing was kept, and adds nothing', async () => {
    const thrown = (): never => {
      throw new Error('channel closed');
    };
    for (const lost of [() => null, thrown]) {
      const h = harness({ answer: lost, passwordUpdate: true });
      const calls = [
        () => h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 }),
        () => h.service.update({ guest: 7, book: GITHUB.id, until: 1 }),
        () => h.service.make(make),
      ];
      for (const call of calls) {
        await expect(call()).rejects.toMatchObject({ name: 'ApiError', code: 'E_UNAVAILABLE' });
      }
      expect(ops(h.sent)).toEqual(['save', 'update', 'make']);
      expect((await h.book.state()).logins.map((login) => login.itemId)).toEqual(['github']);
    }
  });

  it("fails the same way on MAIN's lost: the helper went after 1Password had the call", async () => {
    const h = harness({ answer: () => ({ kind: 'lost' }), passwordUpdate: true });
    const calls = [
      () => h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 }),
      () => h.service.update({ guest: 7, book: GITHUB.id, until: 1 }),
      () => h.service.make(make),
    ];
    for (const call of calls) {
      await expect(call()).rejects.toMatchObject({ code: 'E_UNAVAILABLE', reason: 'peek-answer-lost' });
    }
    expect(ops(h.sent)).toEqual(['save', 'update', 'make']);
    expect((await h.book.state()).logins.map((login) => ({ id: login.itemId, missing: login.missing }))).toEqual([
      { id: 'github', missing: false },
    ]);
  });

  it('still answers failed for a reply it cannot read', async () => {
    const h = harness({ answer: () => ({ kind: 'targets', targets: [] }) });
    expect(await h.service.make(make)).toEqual({ ok: false, code: 'failed' });
    const odd = harness({ answer: () => ({ kind: 'lost', code: 'failed' }) });
    expect(await odd.service.make(make)).toEqual({ ok: false, code: 'failed' });
  });
});

describe('a save whose reply reached no Control Panel', () => {
  it('goes in the book as MAIN kept it, asking MAIN and 1Password nothing, and one it cannot read adds nothing', async () => {
    const h = harness({ answer: () => ({ kind: 'refused', code: 'failed' }) });
    await h.service.addLateSaves([
      { account: 'Personal', saved: SAVED },
      { account: 'Personal', saved: { ...SAVED, itemId: 'leak', password: SECRET } },
      { account: 'Personal', saved: { ...SAVED, itemId: 'extra' }, extra: 1 },
      { account: '', saved: { ...SAVED, itemId: 'no-account' } },
      { account: 'Work', saved: { ...SAVED, itemId: 'not-saved' } },
      'junk',
      null,
    ]);
    expect(h.sent).toEqual([]);
    expect((await h.book.state()).logins.map((login) => login.itemId)).toEqual(['github', 'new1']);
    expect(h.fileText()).not.toContain('S3CRET');
  });
});

describe('telling MAIN the book took a saved login', () => {
  const place = { account: 'Personal', vaultId: 'v1', itemId: 'new1' };
  const make = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null };

  it('only once the book file holds it, for a save, a make and a late save', async () => {
    const saved = harness({ answer: () => ({ kind: 'saved', saved: SAVED }) });
    await saved.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 });
    const made = harness({ answer: () => ({ kind: 'made', saved: SAVED, code: 'frame-moved' }) });
    await made.service.make(make);
    const late = harness();
    await late.service.addLateSaves([{ account: 'Personal', saved: SAVED }, 'junk']);
    for (const h of [saved, made, late]) {
      expect(h.kept.map((one) => one.place)).toEqual([place]);
      expect(h.kept[0]?.file).toContain('"new1"');
    }
  });

  it('also for one the book did not take, so MAIN does not give it to every later Control Panel', async () => {
    let drop = (): void => {};
    const h = harness({
      answer: () => {
        drop();
        return { kind: 'saved', saved: SAVED };
      },
    });
    drop = () => h.dropAccounts();
    expect(await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 })).toMatchObject({
      inBook: false,
    });
    expect(h.kept.map((one) => one.place)).toEqual([place]);
  });

  it('never for a refusal, a reply it cannot read, or a lost answer', async () => {
    for (const answer of [
      () => ({ kind: 'refused', code: 'timed-out' }),
      () => ({ kind: 'saved', saved: { ...SAVED, password: SECRET } }),
      () => ({ kind: 'lost' }),
      () => null,
    ]) {
      const h = harness({ answer });
      await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 }).catch(() => {});
      await h.service.make(make).catch(() => {});
      expect(h.kept).toEqual([]);
    }
  });

  // Mutation: MAIN told on a failed write → MAIN drops the only place that says where 1Password saved the login.
  it('after a failed book write, only once a write tried again lands', async () => {
    const waits: number[] = [];
    const h = harness({
      answer: () => ({ kind: 'saved', saved: SAVED }),
      sleep: (ms) => {
        waits.push(ms);
        if (waits.length === BOOK_WRITE_TRIES - 1) h.writable();
        return Promise.resolve();
      },
    });
    h.readOnly();
    expect(await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 })).toEqual({
      ok: true,
      vault: 'Personal',
      inBook: true,
    });
    expect(h.kept.map((one) => one.place)).toEqual([place]);
    expect(h.kept[0]?.file).toContain('"new1"');
    expect(waits).toEqual(Array.from({ length: BOOK_WRITE_TRIES - 1 }, () => BOOK_WRITE_RETRY_MS));
  });

  it('never while each write fails, for a save, a make and a late save: MAIN keeps it for the next Control Panel', async () => {
    const answers = { save: { kind: 'saved', saved: SAVED }, make: { kind: 'made', saved: SAVED, code: null } };
    for (const op of ['save', 'make', 'late'] as const) {
      const waits: number[] = [];
      const h = harness({
        answer: (request) => (request.op === 'make' ? answers.make : answers.save),
        sleep: (ms) => {
          waits.push(ms);
          return Promise.resolve();
        },
      });
      h.readOnly();
      if (op === 'save') {
        expect(await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 })).toEqual({
          ok: true,
          vault: 'Personal',
          inBook: false,
        });
      } else if (op === 'make') {
        expect(await h.service.make(make)).toEqual({ ok: true, vault: 'Personal', inBook: false, filled: true });
      } else {
        await h.service.addLateSaves([{ account: 'Personal', saved: SAVED }]);
      }
      expect(h.kept).toEqual([]);
      expect(waits).toHaveLength(BOOK_WRITE_TRIES - 1);
      expect(h.fileText()).not.toContain('"new1"');
      // MAIN gives it to the next Control Panel, whose book takes it.
      h.writable();
      await h.service.addLateSaves([{ account: 'Personal', saved: SAVED }]);
      expect(h.kept.map((one) => one.place)).toEqual([place]);
      expect(h.kept[0]?.file).toContain('"new1"');
    }
  });

  it('a late save of a login the book took before its Control Panel went keeps one row for it', async () => {
    const h = harness({ answer: () => ({ kind: 'saved', saved: SAVED }) });
    await h.service.save({ guest: 7, account: 'Personal', vaultId: null, until: 1 });
    const before = (await h.book.state()).logins.find((login) => login.itemId === 'new1');
    await h.service.addLateSaves([{ account: 'Personal', saved: SAVED }]);
    const logins = (await h.book.state()).logins.filter((login) => login.itemId === 'new1');
    expect(logins).toEqual([before]);
    expect(h.kept.map((one) => one.place)).toEqual([place, place]);
  });
});

describe('update', () => {
  it('answers not-allowed while Update is off, asking MAIN nothing', async () => {
    const h = harness();
    expect(await h.service.update({ guest: 7, book: GITHUB.id, until: 1 })).toEqual({ ok: false, code: 'not-allowed' });
    expect(h.sent).toEqual([]);
  });

  it("with Update on, sends the book login's place, and marks it missing when 1Password no longer has it", async () => {
    const h = harness({ passwordUpdate: true });
    expect(await h.service.update({ guest: 7, book: GITHUB.id, until: 9 })).toEqual({
      ok: true,
      vault: 'Personal',
      inBook: true,
    });
    expect(h.sent).toEqual([
      { op: 'update', guest: 7, account: 'Personal', vaultId: 'v1', itemId: 'github', until: 9 },
    ]);
    const gone = harness({ passwordUpdate: true, answer: () => ({ kind: 'refused', code: 'not-found' }) });
    expect(await gone.service.update({ guest: 7, book: GITHUB.id, until: 9 })).toEqual({
      ok: false,
      code: 'not-found',
    });
    expect((await gone.book.state()).logins[0]?.missing).toBe(true);
    const passkey = harness({
      passwordUpdate: true,
      logins: [{ ...GITHUB, methods: { ...GITHUB.methods, passkey: true } }],
    });
    expect(await passkey.service.update({ guest: 7, book: GITHUB.id, until: 9 })).toEqual({
      ok: false,
      code: 'not-allowed',
    });
    expect(await passkey.service.update({ guest: 7, book: 'pb_00000009', until: 9 })).toEqual({
      ok: false,
      code: 'not-found',
    });
    expect(passkey.sent).toEqual([]);
  });
});

describe('make', () => {
  it('asks MAIN to make a password for the frame, and puts the login in the book', async () => {
    const h = harness({ answer: () => ({ kind: 'made', saved: SAVED, code: null }) });
    const input = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null };
    expect(await h.service.make(input)).toEqual({ ok: true, vault: 'Personal', inBook: true, filled: true });
    expect(h.sent).toEqual([{ op: 'make', ...input }]);
    expect((await h.book.state()).logins.map((login) => login.itemId)).toEqual(['github', 'new1']);
  });

  it('says when the login was saved but the form did not get it, and passes a refusal on', async () => {
    const unfilled = harness({ answer: () => ({ kind: 'made', saved: SAVED, code: 'frame-moved' }) });
    const input = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: 'v2' };
    expect(await unfilled.service.make(input)).toEqual({ ok: true, vault: 'Personal', inBook: true, filled: false });
    const refused = harness({ answer: () => ({ kind: 'refused', code: 'no-form' }) });
    expect(await refused.service.make(input)).toEqual({ ok: false, code: 'no-form' });
    const valued = harness({ answer: () => ({ kind: 'made', saved: SAVED, code: null, password: SECRET }) });
    expect(await valued.service.make(input)).toEqual({ ok: false, code: 'failed' });
  });

  it('answers off with Sign in from Peek off and not-found for an account not saved, asking MAIN nothing', async () => {
    const input = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null };
    const off = harness({ settings: { peek: false, agents: false } });
    expect(await off.service.make(input)).toEqual({ ok: false, code: 'off' });
    const h = harness();
    expect(await h.service.make({ ...input, account: 'Work' })).toEqual({ ok: false, code: 'not-found' });
    expect([...off.sent, ...h.sent]).toEqual([]);
  });

  it('whose call ended makes nothing before MAIN is asked; after, cancels only the fill and keeps the saved login', async () => {
    const input = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null };
    const early = harness({ answer: () => ({ kind: 'made', saved: SAVED, code: null }) });
    expect(await early.service.make(input, AbortSignal.abort())).toEqual({ ok: false, code: 'cancelled' });
    expect(early.sent).toEqual([]);

    const call = new AbortController();
    let answerMake: (reply: unknown) => void = () => {};
    const sent: PeekRequest[] = [];
    const h = harness({ answer: null });
    const service = new PeekService({
      book: h.book,
      control: (request) => {
        sent.push(structuredClone(request));
        if (request.op === 'make') return new Promise((resolve) => (answerMake = resolve));
        return Promise.resolve({ kind: 'ok' });
      },
    });
    const pending = service.make(input, call.signal);
    for (let i = 0; i < 50 && sent.length === 0; i += 1) await new Promise((r) => setImmediate(r));
    call.abort();
    expect(sent).toEqual([
      { op: 'make', ...input },
      { op: 'cancel-fill', guest: 7, owner: 'person' },
    ]);
    answerMake({ kind: 'made', saved: SAVED, code: 'cancelled' });
    expect(await pending).toEqual({ ok: true, vault: 'Personal', inBook: true, filled: false });
    expect((await h.book.state()).logins.map((login) => login.itemId)).toEqual(['github', 'new1']);
  });
});

describe('Not now and Never', () => {
  const shown = { guest: 7, until: HELD.until };

  it('Not now asks MAIN to drop the held login the line showed', async () => {
    const h = harness();
    await h.service.notNow(shown);
    expect(h.sent).toEqual([{ op: 'drop-typed', guest: 7, until: HELD.until }]);
  });

  it("Never keeps the held login's registrable domain, or its origin on loopback, and drops the login", async () => {
    const h = harness({ typed: { ...HELD, origin: 'https://www.github.com', host: 'www.github.com' } });
    await h.service.never(shown);
    expect(h.sent).toEqual([
      { op: 'typed', guest: 7 },
      { op: 'drop-typed', guest: 7, until: HELD.until },
    ]);
    expect(await h.book.neverSave()).toEqual(['github.com']);
    await h.service.never(shown);
    expect(await h.book.neverSave()).toEqual(['github.com']);
    const local = harness({ typed: { ...HELD, origin: 'http://localhost:3000', host: 'localhost' } });
    await local.service.never(shown);
    expect(await local.book.neverSave()).toEqual(['http://localhost:3000']);
    const none = harness({ typed: null });
    await none.service.never(shown);
    expect(await none.book.neverSave()).toEqual([]);
    expect(ops(none.sent)).toEqual(['typed']);
    expect(neverSaveSite('https://a.github.io')).toBe('a.github.io');
    expect(neverSaveSite('http://github.com')).toBeNull();
  });

  it('Never for a line whose hold a later submit replaced keeps no site and drops nothing', async () => {
    // MAIN holds a login typed on another site since the line was shown.
    const h = harness({ typed: { ...HELD, origin: 'https://gitlab.com', host: 'gitlab.com', until: HELD.until + 1 } });
    await h.service.never(shown);
    expect(await h.book.neverSave()).toEqual([]);
    expect(ops(h.sent)).toEqual(['typed']);
  });
});

describe('capture', () => {
  it('starts on with the never-save sites, and follows Sign in from Peek, the list and the accounts', async () => {
    const h = harness({ neverSave: ['example.com'] });
    /** The pushes since the last look; `syncCapture()` waits for every push queued before it, and adds one. */
    const pushes = async () => {
      await h.service.syncCapture();
      const seen = h.sent.filter((request) => request.op === 'capture');
      h.sent.length = 0;
      return seen;
    };
    h.service.start();
    const on = { op: 'capture', on: true, neverSave: ['example.com'] };
    expect(await pushes()).toEqual([on, on]);
    await h.book.settings({ agents: true });
    expect(await pushes()).toEqual([on]);
    await h.book.settings({ peek: false });
    const off = { ...on, on: false };
    expect(await pushes()).toEqual([off, off]);
    await h.book.settings({ peek: true });
    expect(await pushes()).toEqual([on, on]);
    await h.book.addNever('github.com');
    const listed = { ...on, neverSave: ['example.com', 'github.com'] };
    expect(await pushes()).toEqual([listed, listed]);
    h.dropAccounts();
    h.book.accountsChanged();
    expect(await pushes()).toEqual([
      { ...listed, on: false },
      { ...listed, on: false },
    ]);
  });

  it('sends MAIN one push at a time', async () => {
    const h = harness();
    const sent: PeekRequest[] = [];
    const answers: Array<() => void> = [];
    const service = new PeekService({
      book: h.book,
      control: (request) => {
        sent.push(request);
        return new Promise((resolve) => answers.push(() => resolve({ kind: 'ok' })));
      },
    });
    const first = service.syncCapture();
    const second = service.syncCapture();
    const turn = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));
    for (let i = 0; i < 50 && sent.length === 0; i += 1) await turn();
    for (let i = 0; i < 10; i += 1) await turn();
    expect(sent).toHaveLength(1);
    answers.shift()?.();
    await first;
    for (let i = 0; i < 50 && sent.length === 1; i += 1) await turn();
    expect(sent).toHaveLength(2);
    answers.shift()?.();
    await second;
  });

  it('does nothing without MAIN', () => {
    const h = harness({ answer: null });
    expect(() => h.service.start()).not.toThrow();
    expect(h.sent).toEqual([]);
  });
});

describe('the book', () => {
  it('keeps the never-save sites in its file, once each, and no secret', async () => {
    const h = harness();
    await h.book.addNever('github.com');
    await h.book.addNever('github.com');
    await h.book.addNever('http://localhost:3000');
    expect(JSON.parse(h.fileText()).neverSave).toEqual(['github.com', 'http://localhost:3000']);
    const again = new PasswordBookService({
      storePath: h.storePath,
      control: undefined,
      accounts: () => Promise.resolve([]),
    });
    expect(await again.neverSave()).toEqual(['github.com', 'http://localhost:3000']);
  });

  it('keeps the newest never-save sites when the list is full, so Never for this site always holds', async () => {
    expect(NEVER_SAVE_MAX).toBe(ServerPeek.PEEK_NEVER_SAVE_MAX);
    const full = Array.from({ length: NEVER_SAVE_MAX }, (_, at) => `s${at}.test`);
    const h = harness({ neverSave: full });
    const pushed: PeekRequest[] = [];
    const service = new PeekService({
      book: h.book,
      control: (request) => {
        pushed.push(structuredClone(request));
        return Promise.resolve({ kind: 'ok' });
      },
    });
    service.start();
    await service.syncCapture();
    pushed.length = 0;
    await h.book.addNever('github.com');
    await service.syncCapture();
    const kept = await h.book.neverSave();
    expect(kept).toHaveLength(NEVER_SAVE_MAX);
    expect(kept.at(-1)).toBe('github.com');
    expect(kept[0]).toBe('s1.test');
    const last = pushed.at(-1);
    expect(last?.op === 'capture' && last.neverSave.includes('github.com')).toBe(true);
  });

  it('adds no saved login past a full book, and none whose fields it would not keep', async () => {
    const full = harness({
      logins: Array.from({ length: 500 }, (_, i) => ({
        ...GITHUB,
        id: `pb_${i.toString(16).padStart(8, '0')}`,
        itemId: `i${i}`,
      })),
    });
    expect(await full.book.addSaved('Personal', SAVED)).toBe('dropped');
    const h = harness();
    expect(await h.book.addSaved('Personal', { ...SAVED, url: 'https://user:pw@github.com' })).toBe('dropped');
    expect(await h.book.addSaved('Personal', SAVED)).toBe('added');
    h.dropAccounts();
    expect(await h.book.addSaved('Personal', { ...SAVED, itemId: 'new2' })).toBe('dropped');
  });

  it('says a saved login it could not write failed, not that it will never take it', async () => {
    const h = harness();
    h.readOnly();
    expect(await h.book.addSaved('Personal', SAVED)).toBe('failed');
    h.writable();
    expect(await h.book.addSaved('Personal', SAVED)).toBe('added');
  });
});

describe('the route inputs', () => {
  it('save, update and make take exactly their keys, a null vault being the personal vault', () => {
    expect(peekSaveInput({ guest: 7, account: 'Personal', vaultId: null, until: 9 })).toEqual({
      guest: 7,
      account: 'Personal',
      vaultId: null,
      until: 9,
    });
    expect(peekUpdateInput({ guest: 7, book: GITHUB.id, until: 9 })).toEqual({ guest: 7, book: GITHUB.id, until: 9 });
    expect(peekHoldInput({ guest: 7, until: 9 })).toEqual({ guest: 7, until: 9 });
    const make = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: 'v2' };
    expect(peekMakeInput(make)).toEqual(make);
    for (const [read, bad] of [
      [peekSaveInput, { guest: 7, account: 'Personal', until: 9 }],
      [peekSaveInput, { guest: 7, account: 'Personal', vaultId: null }],
      [peekSaveInput, { guest: 7, account: 'Personal', vaultId: null, until: -1 }],
      [peekSaveInput, { guest: 7, account: 'Personal', vaultId: null, until: 1.5 }],
      [peekSaveInput, { guest: 7, account: '', vaultId: null, until: 9 }],
      [peekSaveInput, { guest: 7, account: 'Personal', vaultId: '', until: 9 }],
      [peekSaveInput, { guest: 7, account: 'Personal', vaultId: null, until: 9, password: SECRET }],
      [peekSaveInput, null],
      [peekUpdateInput, { guest: 7, until: 9 }],
      [peekUpdateInput, { guest: 7, book: GITHUB.id }],
      [peekUpdateInput, { guest: 7, book: 'github', until: 9 }],
      [peekUpdateInput, { guest: 0, book: GITHUB.id, until: 9 }],
      [peekMakeInput, { ...make, frame: undefined }],
      [peekMakeInput, { guest: 7, frame: 'f1', account: 'Personal', vaultId: null }],
      [peekMakeInput, { ...make, origin: '' }],
      [peekMakeInput, { ...make, frame: '' }],
      [peekMakeInput, { ...make, frame: 'f'.repeat(65) }],
      [peekGuestInput, { guest: 7, site: 'github.com' }],
      [peekHoldInput, { guest: 7 }],
      [peekHoldInput, { guest: 7, until: -1 }],
      [peekHoldInput, { guest: 7, until: 9, site: 'github.com' }],
    ] as const) {
      expect(() => read(bad), JSON.stringify(bad)).toThrow(expect.objectContaining({ code: 'E_BAD_REQUEST' }));
    }
  });
});

describe('the routes', () => {
  it('serve offer, save, update, make, not-now and never through the route table', async () => {
    const h = harness({
      answer: (request) =>
        request.op === 'save'
          ? { kind: 'saved', saved: SAVED }
          : request.op === 'make'
            ? { kind: 'made', saved: SAVED, code: null }
            : { kind: 'ok' },
    });
    const ctx = { peek: h.service } as unknown as MainApiContext;
    const call = (path: string, body: unknown) =>
      dispatchMain(ctx, {
        method: 'POST',
        pathname: `/api/onepassword/peek/${path}`,
        query: new URLSearchParams(),
        body,
      });
    expect(await call('offer', { guest: 7 })).toMatchObject({ ok: true, body: { kind: 'save', username: 'new-octo' } });
    expect(await call('save', { guest: 7, account: 'Personal', vaultId: null, until: 9 })).toMatchObject({
      ok: true,
      body: { ok: true, vault: 'Personal', inBook: true },
    });
    expect(await call('update', { guest: 7, book: GITHUB.id, until: 9 })).toMatchObject({
      ok: true,
      body: { ok: false, code: 'not-allowed' },
    });
    const make = { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null };
    expect(await call('make', make)).toMatchObject({
      ok: true,
      body: { ok: true, inBook: true, filled: true },
    });
    expect(await call('not-now', { guest: 7, until: HELD.until })).toMatchObject({ ok: true, body: {} });
    expect(await call('never', { guest: 7, until: HELD.until })).toMatchObject({ ok: true, body: {} });
    expect(await call('save', { guest: 7 })).toMatchObject({ status: 400 });
    expect(await call('not-now', { guest: 7 })).toMatchObject({ status: 400 });
    expect(await call('never', { guest: 7 })).toMatchObject({ status: 400 });
    expect(ops(h.sent)).toEqual(['typed', 'save', 'make', 'drop-typed', 'typed', 'drop-typed']);
    const bare = {} as unknown as MainApiContext;
    const none = await dispatchMain(bare, {
      method: 'POST',
      pathname: '/api/onepassword/peek/offer',
      query: new URLSearchParams(),
      body: { guest: 7 },
    });
    expect(none).toMatchObject({ ok: false, code: 'E_UNAVAILABLE' });
  });
});

describe("reading MAIN's save replies", () => {
  it('takes typed, saved and made with exactly their keys, and nothing that carries a password', () => {
    const good: PeekReply[] = [
      { kind: 'typed', typed: null },
      { kind: 'typed', typed: HELD },
      { kind: 'typed', typed: { ...HELD, username: null } },
      { kind: 'saved', saved: SAVED },
      { kind: 'saved', saved: { ...SAVED, username: null, vault: '' } },
      { kind: 'made', saved: SAVED, code: null },
      { kind: 'made', saved: SAVED, code: 'no-form' },
    ];
    for (const reply of good) expect(readPeekReply(structuredClone(reply))).toEqual(reply);
    for (const bad of [
      { kind: 'typed' },
      { kind: 'typed', typed: { ...HELD, password: SECRET } },
      { kind: 'typed', typed: { ...HELD, username: '' } },
      { kind: 'typed', typed: { ...HELD, until: -1 } },
      { kind: 'typed', typed: null, extra: 1 },
      { kind: 'saved', saved: { ...SAVED, password: SECRET } },
      { kind: 'saved', saved: { ...SAVED, itemId: '' } },
      { kind: 'saved', saved: { ...SAVED, title: '' } },
      { kind: 'saved', saved: SAVED, password: SECRET },
      { kind: 'made', saved: SAVED },
      { kind: 'made', saved: SAVED, code: 'nope' },
      { kind: 'made', saved: SAVED, code: null, password: SECRET },
      { kind: 'created', vaultId: 'v1', itemId: 'i1', vault: 'Personal' },
    ]) {
      expect(readPeekReply(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

describe("the page's copy of the save route types", () => {
  it('has the same types as the server', () => {
    expectTypeOf<PagePeek.PeekOffer>().toEqualTypeOf<ServerPeek.PeekOffer>();
    expectTypeOf<PagePeek.PeekSaveVault>().toEqualTypeOf<ServerPeek.PeekSaveVault>();
    expectTypeOf<PagePeek.PeekSaveInput>().toEqualTypeOf<ServerPeek.PeekSaveInput>();
    expectTypeOf<PagePeek.PeekUpdateInput>().toEqualTypeOf<ServerPeek.PeekUpdateInput>();
    expectTypeOf<PagePeek.PeekHoldInput>().toEqualTypeOf<ServerPeek.PeekHoldInput>();
    expectTypeOf<PagePeek.PeekMakeInput>().toEqualTypeOf<ServerPeek.PeekMakeInput>();
    expectTypeOf<PagePeek.PeekSaveResult>().toEqualTypeOf<ServerPeek.PeekSaveResult>();
    expectTypeOf<PagePeek.PeekMakeResult>().toEqualTypeOf<ServerPeek.PeekMakeResult>();
    expect(PagePeek.PEEK_USERNAME_MAX).toBe(ServerPeek.PEEK_USERNAME_MAX);
  });
});
