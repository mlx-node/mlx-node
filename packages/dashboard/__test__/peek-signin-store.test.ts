/**
 * @vitest-environment happy-dom
 */

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { onSigninSnapshot, setTabGuest, signinFor } from '../ui/src/lib/peek-signin.js';
import { type PeekSnapshot, WEB_SIGNIN_MESSAGE } from '../ui/src/lib/peek-types.js';

function snapshot(guest: number, over: Partial<PeekSnapshot> = {}): PeekSnapshot {
  return {
    guest,
    mainOrigin: 'https://github.com',
    fillable: true,
    forms: [
      { frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'login', top: true, getForm: false },
    ],
    flow: null,
    passkey: null,
    typed: null,
    ...over,
  };
}

/** Plays the desktop preload: a window message from this window itself. */
function post(data: unknown, source: MessageEventSource | null = window): void {
  window.dispatchEvent(new MessageEvent('message', { data, source }));
}

let off: Array<() => void> = [];
afterEach(() => {
  for (const stop of off) stop();
  off = [];
});

describe('the Peek sign-in store', () => {
  it("keeps each page's latest snapshot for the tab that shows it", () => {
    setTabGuest(1, 41);
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: snapshot(41) });
    expect(signinFor(1)).toEqual(snapshot(41));
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: snapshot(41, { forms: [] }) });
    expect(signinFor(1)?.forms).toEqual([]);
    expect(signinFor(2)).toBeNull();
    setTabGuest(1, null);
  });

  it('keeps a snapshot that arrives before its tab knows its page', () => {
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: snapshot(42) });
    setTabGuest(2, 42);
    expect(signinFor(2)).toEqual(snapshot(42));
    setTabGuest(2, null);
  });

  it("forgets a page's snapshot once no tab shows it", () => {
    setTabGuest(3, 43);
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: snapshot(43) });
    setTabGuest(3, null);
    expect(signinFor(3)).toBeNull();
    setTabGuest(3, 43);
    expect(signinFor(3)).toBeNull();
    setTabGuest(3, null);
  });

  it('ignores a snapshot the reader refuses', () => {
    setTabGuest(4, 44);
    const seen: PeekSnapshot[] = [];
    off.push(onSigninSnapshot((one) => seen.push(one)));
    for (const bad of [
      { ...snapshot(44), guest: 0 },
      { ...snapshot(44), flow: { phase: 'waiting' } },
      {
        ...snapshot(44),
        forms: [{ frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'x', top: true }],
      },
      null,
      'snapshot',
    ]) {
      post({ type: WEB_SIGNIN_MESSAGE, snapshot: bad });
    }
    post({ type: 'mlx:web-command', snapshot: snapshot(44) });
    post(snapshot(44));
    expect(signinFor(4)).toBeNull();
    expect(seen).toEqual([]);
    setTabGuest(4, null);
  });

  it('ignores a snapshot from another window or frame', () => {
    setTabGuest(5, 45);
    const seen: PeekSnapshot[] = [];
    off.push(onSigninSnapshot((one) => seen.push(one)));
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: snapshot(45) }, null);
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: snapshot(45) }, {} as MessageEventSource);
    expect(signinFor(5)).toBeNull();
    expect(seen).toEqual([]);
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: snapshot(45) });
    expect(seen).toEqual([snapshot(45)]);
    setTabGuest(5, null);
  });

  it('keeps only what the reader rebuilt, not extra keys', () => {
    setTabGuest(6, 46);
    post({ type: WEB_SIGNIN_MESSAGE, snapshot: { ...snapshot(46), extra: 'S3CRET' } });
    expect(JSON.stringify(signinFor(6))).not.toContain('S3CRET');
    setTabGuest(6, null);
  });
});
