/**
 * A page that asks for a passkey, over the real chain: the real frame preload's watch runs in a fake page world (rebuilt
 * from its own source, as `contextBridge.executeInMainWorld` runs it), its message crosses the real isolated-world
 * check, a `structuredClone` and the real Electron glue into MAIN's real coordinator, whose snapshot the page's real
 * reader and sheet rules read. The page then tells the dashboard's real `PeekService`, and the real Password book
 * login gains the Passkey chip. The real `@1password/sdk` is never loaded here.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { chipTooltip, loginRowModel } from '../../dashboard/ui/src/lib/password-book-view.js';
import {
  matchOrigins,
  passkeyAsked,
  passkeyKey,
  passkeySheetModel,
} from '../../dashboard/ui/src/lib/peek-signin-view.js';
import type { PeekSnapshot } from '../../dashboard/ui/src/lib/peek-types.js';
import { PASSKEY_REPORT_MS, PUSH_DEBOUNCE_MS } from '../src/main/peek-signin.js';
import { cleanSeams, seam, turn, until } from './peek-seam-fixture.js';

beforeEach(() => {
  // Timers are fake; `setImmediate` stays real, as the IPC turn and the book file's I/O need it.
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date', 'performance'] });
});

afterEach(() => {
  vi.useRealTimers();
  cleanSeams();
});

const ASK = { publicKey: { challenge: new Uint8Array([9, 8, 7]), rpId: 'github.com' } };

/** A promise the test settles. */
function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
  let resolve: (value: T) => void = () => undefined;
  const promise = new Promise<T>((yes) => {
    resolve = yes;
  });
  return { promise, resolve };
}

describe('a passkey request over the real chain', () => {
  it('reaches the sheet on each system, and the Password book login gains the Passkey chip', async () => {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] });
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    const latest = (): PeekSnapshot => {
      vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
      const snapshot = s.snapshots.at(-1);
      if (snapshot === undefined) throw new Error('the window got no snapshot');
      return structuredClone(snapshot);
    };

    const answer = deferred<string>();
    const world = s.frameDocument.pageWorld(() => answer.promise);
    const result = world.credentials.get(ASK);
    expect(result).toBe(answer.promise);
    await until(() => (s.signin.snapshot(7)?.passkey ?? null) !== null);
    const at = Date.now();
    const asked = latest();
    expect(asked.passkey).toEqual({ origin: 'https://github.com', host: 'github.com', op: 'get', phase: 'start', at });

    const match = structuredClone(await s.peek.matchLogins(matchOrigins(asked)));
    const github = match.logins.find((one) => one.title === 'GitHub');
    if (github === undefined) throw new Error('the match lacks GitHub');
    expect(passkeySheetModel(asked, match, 'mac', 'Safari')).toMatchObject({
      model: {
        label: 'This site asks for a passkey',
        title: 'github.com asks for a passkey',
        body: ['Portato cannot use passkeys on macOS yet. Apple must first approve Portato as a web browser.'],
        primary: 'Use the password',
        cancel: 'Close',
      },
      action: { kind: 'use-password', login: github },
      live: false,
    });
    expect(passkeySheetModel(asked, { ...match, logins: [] }, 'mac', 'Safari')?.model.primary).toBe('Open in Safari');
    expect(passkeySheetModel(asked, match, 'windows', 'Edge')).toMatchObject({
      model: {
        label: 'Sign in with a passkey',
        title: 'Sign in to github.com with a passkey',
        waiting: 'Waiting for Windows Security',
        primary: null,
        cancel: 'Cancel',
      },
      live: true,
    });
    expect(passkeySheetModel(asked, match, 'linux', 'Firefox')).toBeNull();

    // The page tells the book on the start; the GitHub login gains the chip, with its tooltip.
    const started = passkeyAsked(asked);
    expect(started).toEqual({ key: passkeyKey(asked), origin: 'https://github.com' });
    if (started === null) throw new Error('no start to tell');
    await s.peek.passkeySeen(started.origin);
    const login = (await s.book.state()).logins.find((one) => one.title === 'GitHub');
    if (login === undefined) throw new Error('the book lost GitHub');
    expect(login.methods.passkey).toBe(true);
    const row = loginRowModel(login);
    expect(row.chips).toContain('Passkey');
    expect(chipTooltip('Passkey', 'mac')).toBe(
      'Signs in through the system window. Portato never reads a passkey. Not yet on macOS.',
    );

    // Windows Security answers: the page gets its credential, and the Windows sheet closes itself.
    answer.resolve('credential');
    await expect(result).resolves.toBe('credential');
    await until(() => s.signin.snapshot(7)?.passkey?.phase === 'end');
    const ended = latest();
    expect(ended.passkey).toMatchObject({ phase: 'end', op: 'get', at: asked.passkey?.at });
    expect(passkeySheetModel(ended, match, 'windows', 'Edge')).toBeNull();
    expect(passkeySheetModel(ended, match, 'mac', 'Safari')?.model.title).toBe('github.com asks for a passkey');
    // The same request: the page told the book once already.
    expect(passkeyAsked(ended)?.key).toBe(started.key);
    expect(s.signin.heldValues()).toBe(0);
  });

  it('keeps the Windows sheet up while a call waits, though a second call is refused at once', async () => {
    const s = seam();
    const first = deferred<string>();
    const refusal = new Error('A request is already pending.');
    const answers = [first.promise, Promise.reject(refusal)];
    const world = s.frameDocument.pageWorld(() => answers.shift());
    const waiting = world.credentials.get(ASK);
    await expect(world.credentials.get(ASK)).rejects.toBe(refusal);
    await until(() => (s.signin.snapshot(7)?.passkey ?? null) !== null);
    for (let i = 0; i < 5; i += 1) await turn();
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const shown = structuredClone(s.snapshots.at(-1));
    expect(shown?.passkey?.phase).toBe('start');
    expect(passkeySheetModel(shown ?? null, null, 'windows', 'Edge')?.model.waiting).toBe(
      'Waiting for Windows Security',
    );
    first.resolve('credential');
    await expect(waiting).resolves.toBe('credential');
    await until(() => s.signin.snapshot(7)?.passkey?.phase === 'end');
  });

  it('tells the Password book of a request that ended within the push delay', async () => {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] });
    const world = s.frameDocument.pageWorld(() => Promise.reject(new Error('NotAllowedError')));
    await expect(world.credentials.get(ASK)).rejects.toThrow('NotAllowedError');
    await until(() => s.signin.snapshot(7)?.passkey?.phase === 'end');
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const pushed = s.snapshots.filter((one) => one.passkey !== null).map((one) => structuredClone(one));
    expect(pushed.map((one) => one.passkey?.phase)).toEqual(['end']);
    const told = passkeyAsked(pushed[0] ?? null);
    expect(told?.origin).toBe('https://github.com');
    if (told === null) throw new Error('nothing to tell');
    await s.peek.passkeySeen(told.origin);
    const login = (await s.book.state()).logins.find((one) => one.title === 'GitHub');
    expect(login?.methods.passkey).toBe(true);
  });

  it('takes nothing another frame or origin posts, and counts one start in the rate window', async () => {
    const s = seam();
    const world = s.frameDocument.pageWorld(() => new Promise(() => undefined));
    const spoof = { type: 'mlx:passkey', op: 'create', phase: 'start' };
    s.frameDocument.postFrom({ name: 'ad frame' }, 'https://github.com', spoof);
    s.frameDocument.postFrom({ name: 'ad frame' }, 'https://ads.test', spoof);
    for (let i = 0; i < 5; i += 1) await turn();
    expect(s.signin.snapshot(7)?.passkey ?? null).toBeNull();
    void world.credentials.get(ASK);
    await until(() => (s.signin.snapshot(7)?.passkey ?? null) !== null);
    const first = s.signin.snapshot(7)?.passkey;
    expect(first).toMatchObject({ op: 'get', phase: 'start' });
    void world.credentials.create(ASK);
    for (let i = 0; i < 5; i += 1) await turn();
    expect(s.signin.snapshot(7)?.passkey).toEqual(first);
    vi.advanceTimersByTime(PASSKEY_REPORT_MS);
    void world.credentials.create(ASK);
    await until(() => s.signin.snapshot(7)?.passkey?.op === 'create');
    expect(s.signin.snapshot(7)?.passkey).toMatchObject({ op: 'create', phase: 'start' });
  });
});
