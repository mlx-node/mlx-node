/**
 * Save and Make, end to end in one process: the real `PeekService` arms capture through the real broker and readers;
 * the real `frame.cts` builds the typed-password submit report from what the person typed, which crosses an IPC turn
 * and the real Electron glue into the real coordinator; then the real `offer` and `save` (or `make`) go through MAIN to
 * the real helper (fake SDK, whose `items.create` records what it got). The typed or made password reaches the SDK and
 * the frame only: no Control Panel reply, snapshot, log, the book file or the agent's `list_logins` holds it. The real
 * `@1password/sdk` is never loaded here.
 */

import { existsSync, readFileSync } from 'node:fs';

import { AgentLogins } from '@mlx-node/dashboard';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { PEEK_LOG, PUSH_DEBOUNCE_MS } from '../src/main/peek-signin.js';
import { FRAME_ASK_USERNAME_CHANNEL, FRAME_FILL_CHANNEL, TYPED_HOLD_MS } from '../src/onepassword/peek-protocol.js';
import type { FieldInfo } from '../src/preload/frame.cjs';
import { cleanSeams, GITHUB_FIELDS, MADE_PASSWORD, seam, until } from './peek-seam-fixture.js';

const TYPED = 'S3CRET-typed-8d41';

const SIGNUP_FIELDS: FieldInfo[] = [
  { ...(GITHUB_FIELDS[0] as FieldInfo), type: 'email', autocomplete: 'email', name: 'email', id: 'email' },
  { ...(GITHUB_FIELDS[1] as FieldInfo), autocomplete: 'new-password', name: 'password', id: 'password' },
  { ...(GITHUB_FIELDS[1] as FieldInfo), autocomplete: 'new-password', name: 'confirm', id: 'confirm' },
];

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
});

afterEach(() => {
  vi.useRealTimers();
  cleanSeams();
});

/** Every place a value must not reach. */
async function expectNoValue(s: ReturnType<typeof seam>, value: string, also: unknown[] = []): Promise<void> {
  const logins = new AgentLogins({ book: s.book, brokerDir: '/nowhere' });
  await s.book.settings({ agents: true });
  const listed = await logins.answer(
    { mode: 'agent', sessionId: 's1', key: 'k' } as never,
    { tool: 'list_logins', site: 'https://github.com' },
    new AbortController().signal,
  );
  expect(JSON.stringify(listed)).toContain('github.com');
  for (const text of [
    s.toPanel,
    s.snapshots,
    s.logs,
    s.hostLogs,
    s.events,
    readFileSync(s.bookPath, 'utf8'),
    listed,
    ...also,
  ].map((one) => (typeof one === 'string' ? one : JSON.stringify(one)))) {
    expect(text).not.toContain(value);
  }
  for (const line of s.logs) expect(Object.values(PEEK_LOG)).toContain(line);
  expect(s.signin.heldValues()).toBe(0);
}

describe('the seam: a typed password saved, and a made one filled', () => {
  it('holds what the person typed only in MAIN, and Save sends it to 1Password and puts the login in the book', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);

    s.frameDocument.type(0, 'octo-new');
    s.frameDocument.type(1, TYPED);
    s.frameDocument.submit();
    await until(() => s.signin.heldValues() === 1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.snapshots.at(-1)?.typed).toEqual({ host: 'github.com', username: 'octo-new', until: expect.any(Number) });
    const holdUntil = s.snapshots.at(-1)?.typed?.until ?? 0;

    const offer = await s.peek.offer(7);
    expect(offer).toEqual({
      kind: 'save',
      username: 'octo-new',
      vaults: [{ account: 'Personal', vaultId: null, label: 'Personal' }],
    });
    expect(await s.peek.save({ guest: 7, account: 'Personal', vaultId: null, until: holdUntil })).toEqual({
      ok: true,
      vault: 'Personal',
      inBook: true,
    });

    expect(s.creates).toEqual([
      {
        category: 'Login',
        vaultId: 'v1',
        title: 'github.com',
        fields: [
          { id: 'username', title: 'username', fieldType: 'Text', value: 'octo-new' },
          { id: 'password', title: 'password', fieldType: 'Concealed', value: TYPED },
        ],
        websites: [{ url: 'https://github.com', label: 'website', autofillBehavior: 'AnywhereOnWebsite' }],
      },
    ]);
    const { logins } = await s.book.state();
    expect(logins).toMatchObject([{ itemId: 'new1', title: 'github.com', username: 'octo-new', vault: 'Personal' }]);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.snapshots.at(-1)?.typed).toBeNull();
    await expectNoValue(s, TYPED, [offer]);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('starts no second hold when the page submits the same form again by itself, after Not now and after the hold ran out', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    s.frameDocument.type(0, 'octo-new');
    s.frameDocument.type(1, TYPED);
    s.frameDocument.submit();
    await until(() => s.signin.heldValues() === 1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const holdUntil = s.snapshots.at(-1)?.typed?.until ?? 0;
    await s.peek.notNow({ guest: 7, until: holdUntil });
    expect(s.signin.heldValues()).toBe(0);
    s.frameDocument.submitAgain();
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve));
    expect(s.signin.heldValues()).toBe(0);
    // The person submits again, typing nothing new; then the hold of a new typing runs out and the page submits.
    s.frameDocument.submit();
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve));
    expect(s.signin.heldValues()).toBe(0);
    s.frameDocument.type(1, TYPED);
    s.frameDocument.submit();
    await until(() => s.signin.heldValues() === 1);
    vi.advanceTimersByTime(TYPED_HOLD_MS);
    expect(s.signin.heldValues()).toBe(0);
    s.frameDocument.submitAgain();
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve));
    expect(s.signin.heldValues()).toBe(0);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.snapshots.at(-1)?.typed).toBeNull();
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('keeps nothing the person typed while Sign in from Peek is off', async () => {
    const s = seam();
    await s.book.settings({ peek: false });
    s.peek.start();
    await s.peek.syncCapture();
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    s.frameDocument.type(1, TYPED);
    s.frameDocument.submit();
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve));
    expect(s.signin.heldValues()).toBe(0);
    expect(await s.peek.offer(7)).toEqual({ kind: 'none' });
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('Make asks the sign-up form for its email, saves a made password, and fills both password boxes', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    const page = s.navigate('https://github.com/signup', SIGNUP_FIELDS);
    page.show();
    await until(() => s.signin.snapshot(7)?.forms.some((form) => form.kind === 'signup') === true);
    const form = s.signin.snapshot(7)?.forms[0];
    if (form === undefined) throw new Error('no form');
    page.type(0, 'me@example.com');

    const { frame, origin } = form;
    const made = await s.peek.make({ guest: 7, frame, origin, account: 'Personal', vaultId: null });
    expect(made).toEqual({ ok: true, vault: 'Personal', inBook: true, filled: true });
    expect(s.toFrame.map((one) => one.channel)).toEqual([FRAME_ASK_USERNAME_CHANNEL, FRAME_FILL_CHANNEL]);
    expect(page.inputs.map((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual([
      [],
      [`value=${MADE_PASSWORD}`],
      [`value=${MADE_PASSWORD}`],
    ]);
    const created = s.creates[0] as { title: string; fields: Array<{ id: string; value: string }> };
    expect(created.title).toBe('github.com');
    expect(created.fields).toEqual([
      { id: 'username', title: 'username', fieldType: 'Text', value: 'me@example.com' },
      { id: 'password', title: 'password', fieldType: 'Concealed', value: MADE_PASSWORD },
    ]);
    expect((await s.book.state()).logins).toMatchObject([{ username: 'me@example.com', title: 'github.com' }]);

    // The made password the person did not change is no typed password to save again.
    page.submit();
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve));
    await expectNoValue(s, MADE_PASSWORD, [made]);
    s.guest.emit('destroyed');
    s.host.dispose();
  });
});

describe('the seam: 1Password saved, and the helper went before it said so', () => {
  /** What the route's call ends with: its answer, or the error it failed with. */
  const outcome = (call: Promise<unknown>): Promise<unknown> =>
    call.then(
      (answer) => ({ answer }),
      (error: unknown) => error,
    );

  /** No reply, snapshot, log or book file holds `value`, and MAIN holds none. */
  const expectKept = (s: ReturnType<typeof seam>, value: string, ended: unknown): void => {
    const book = existsSync(s.bookPath) ? readFileSync(s.bookPath, 'utf8') : '';
    for (const text of [s.toPanel, s.snapshots, s.logs, s.hostLogs, s.events, book, ended]) {
      expect(JSON.stringify(text)).not.toContain(value);
    }
    expect(s.signin.heldValues()).toBe(0);
  };

  it('a Make fails as lost, never as "nothing was kept", fills nothing, and keeps nothing', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    const page = s.navigate('https://github.com/signup', SIGNUP_FIELDS);
    page.show();
    await until(() => s.signin.snapshot(7)?.forms.some((form) => form.kind === 'signup') === true);
    const form = s.signin.snapshot(7)?.forms[0];
    if (form === undefined) throw new Error('no form');
    const release = s.holdHelper();
    const made = outcome(
      s.peek.make({ guest: 7, frame: form.frame, origin: form.origin, account: 'Personal', vaultId: null }),
    );
    await until(() => s.creates.length === 1);
    s.exitHelper();
    expect(await made).toMatchObject({ name: 'ApiError', code: 'E_UNAVAILABLE', reason: 'peek-answer-lost' });
    release();
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve));
    expect(s.toFrame.map((one) => one.channel)).toEqual([FRAME_ASK_USERNAME_CHANNEL]);
    expect(page.inputs.map((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual([[], [], []]);
    expect((await s.book.state()).logins).toEqual([]);
    expectKept(s, MADE_PASSWORD, await made);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('a Make fails as lost when 1Password kept the item and the SDK call then failed, and fills nothing', async () => {
    for (const error of [new Error('IPC operation failed: -4'), new Error('something went wrong')]) {
      const s = seam();
      s.peek.start();
      await s.peek.syncCapture();
      const page = s.navigate('https://github.com/signup', SIGNUP_FIELDS);
      page.show();
      await until(() => s.signin.snapshot(7)?.forms.some((form) => form.kind === 'signup') === true);
      const form = s.signin.snapshot(7)?.forms[0];
      if (form === undefined) throw new Error('no form');
      s.failCreate(error);
      const made = outcome(
        s.peek.make({ guest: 7, frame: form.frame, origin: form.origin, account: 'Personal', vaultId: null }),
      );
      expect(await made).toMatchObject({ name: 'ApiError', code: 'E_UNAVAILABLE', reason: 'peek-answer-lost' });
      expect(s.creates).toHaveLength(1);
      expect(s.toFrame.map((one) => one.channel)).toEqual([FRAME_ASK_USERNAME_CHANNEL]);
      expect(page.inputs.map((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual([[], [], []]);
      expect((await s.book.state()).logins).toEqual([]);
      expectKept(s, MADE_PASSWORD, await made);
      s.guest.emit('destroyed');
      s.host.dispose();
    }
  });

  it('a Save fails as lost too', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    s.frameDocument.type(0, 'octo-new');
    s.frameDocument.type(1, TYPED);
    s.frameDocument.submit();
    await until(() => s.signin.heldValues() === 1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const holdUntil = s.snapshots.at(-1)?.typed?.until ?? 0;
    const release = s.holdHelper();
    const saved = outcome(s.peek.save({ guest: 7, account: 'Personal', vaultId: null, until: holdUntil }));
    await until(() => s.creates.length === 1);
    s.exitHelper();
    expect(await saved).toMatchObject({ name: 'ApiError', code: 'E_UNAVAILABLE', reason: 'peek-answer-lost' });
    release();
    expect((await s.book.state()).logins).toEqual([]);
    expectKept(s, TYPED, await saved);
    s.guest.emit('destroyed');
    s.host.dispose();
  });
});
