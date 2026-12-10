/**
 * The window's "the Password book changed" signal (`ui/src/lib/book-changed.ts`): every call that changes the book, or
 * whether Peek may fill, tells the book page, the Integrations row and each Peek tab's key once it settles; the calls
 * that only read tell nobody. Also the Peek match asked once more after a failure (`peekMatchAgain`). The page's API
 * client is a fake: no Control Panel runs here.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { bookChanged, bookGeneration, changesBook, subscribeBookChanged } from '../ui/src/lib/book-changed.js';
import { addKeyToBook, addToBook, bookCandidates } from '../ui/src/lib/password-book-calls.js';
import {
  onePasswordAccounts,
  PEEK_MATCH_RETRY_MS,
  peekCancel,
  peekClear,
  peekFill,
  peekMake,
  peekMatch,
  peekMatchAgain,
  peekNever,
  peekNotNow,
  peekOffer,
  peekPasskeySeen,
  peekSave,
  peekSearch,
  peekUpdate,
  removeFromBook,
} from '../ui/src/lib/peek-signin-calls.js';

const api = vi.hoisted(() => ({
  calls: [] as Array<{ method: string; path: string }>,
  /** Each call's answer, in order; past the list, `{}`. */
  answers: [] as unknown[],
}));

function answer(method: string, path: string): Promise<unknown> {
  api.calls.push({ method, path });
  const next = api.answers.shift();
  return next === 'fail' ? Promise.reject(new Error('no answer')) : Promise.resolve(next ?? {});
}

vi.mock('../ui/src/lib/api.js', async (importOriginal) => {
  const real = await importOriginal<typeof import('../ui/src/lib/api.js')>();
  return {
    ...real,
    mutate: (method: string, path: string) => answer(method, path),
    getJson: (path: string) => answer('GET', path),
  };
});

beforeEach(() => {
  api.calls = [];
  api.answers = [];
});

afterEach(() => {
  vi.useRealTimers();
});

const HOLD = { guest: 7, until: 1 };

describe('the book-changed signal', () => {
  it('tells every reader once per change, until it stops listening', () => {
    const heard: string[] = [];
    const stopA = subscribeBookChanged(() => heard.push('a'));
    const stopB = subscribeBookChanged(() => heard.push('b'));
    const before = bookGeneration();
    bookChanged();
    stopA();
    bookChanged();
    stopB();
    bookChanged();
    expect(heard).toEqual(['a', 'b', 'b']);
    expect(bookGeneration()).toBe(before + 3);
  });

  it('tells the readers once a call settles, failed too, and passes its answer or its error on', async () => {
    const before = bookGeneration();
    await expect(changesBook(Promise.resolve('kept'))).resolves.toBe('kept');
    expect(bookGeneration()).toBe(before + 1);
    await expect(changesBook(Promise.reject(new Error('gone')))).rejects.toThrow('gone');
    expect(bookGeneration()).toBe(before + 2);
  });

  it('is told after each call that changes the book or whether Peek may fill, and never after a read', async () => {
    const changing: Array<[string, () => Promise<unknown>]> = [
      ['remove from book', () => removeFromBook('b1')],
      ['save', () => peekSave({ guest: 7, account: 'Personal', vaultId: 'v1', until: 1 })],
      ['update', () => peekUpdate({ guest: 7, book: 'b1', until: 1 })],
      ['make', () => peekMake({ guest: 7, frame: 'f1', origin: 'https://github.com', account: 'A', vaultId: 'v1' })],
      ['passkey seen', () => peekPasskeySeen('https://github.com')],
      ['add logins', () => addToBook({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'i1' }] })],
      [
        'add a key',
        () =>
          addKeyToBook({
            account: 'Personal',
            vaultId: 'v1',
            itemId: 'k1',
            sectionId: null,
            fieldId: 'credential',
            use: { kind: 'remote', hostId: 'h1' },
          }),
      ],
    ];
    for (const [name, call] of changing) {
      const before = bookGeneration();
      await call();
      expect(bookGeneration(), name).toBe(before + 1);
      api.answers = ['fail'];
      await call().catch(() => {});
      expect(bookGeneration(), `${name}, failed`).toBe(before + 2);
    }
    const reading: Array<[string, () => Promise<unknown>]> = [
      ['match', () => peekMatch(['https://github.com'])],
      [
        'fill',
        () => peekFill({ guest: 7, frame: 'f1', origin: 'https://github.com', pick: { book: 'b1' }, step: 'login' }),
      ],
      ['cancel', () => peekCancel(7)],
      ['clear', () => peekClear(7)],
      ['search', () => peekSearch('git', 'https://github.com')],
      ['offer', () => peekOffer(7)],
      ['not now', () => peekNotNow(HOLD)],
      ['never', () => peekNever(HOLD)],
      ['accounts', () => onePasswordAccounts().catch(() => [])],
      ['candidates', () => bookCandidates()],
    ];
    const before = bookGeneration();
    for (const [, call] of reading) await call();
    expect(bookGeneration()).toBe(before);
  });
});

describe('the Peek match asked again', () => {
  const MATCH = { enabled: true, logins: [] };

  it('asks once more after a pause when the first ask fails, and gives that answer', async () => {
    vi.useFakeTimers();
    api.answers = ['fail', MATCH];
    const answered = peekMatchAgain(['https://github.com'], new AbortController().signal);
    await vi.advanceTimersByTimeAsync(PEEK_MATCH_RETRY_MS - 1);
    expect(api.calls).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    await expect(answered).resolves.toEqual(MATCH);
    expect(api.calls).toEqual([
      { method: 'POST', path: '/onepassword/peek/match' },
      { method: 'POST', path: '/onepassword/peek/match' },
    ]);
  });

  it('gives up after the second failure, and asks no more once stopped', async () => {
    vi.useFakeTimers();
    api.answers = ['fail', 'fail'];
    const twice = peekMatchAgain(['https://github.com'], new AbortController().signal);
    const failed = expect(twice).rejects.toThrow('no answer');
    await vi.advanceTimersByTimeAsync(PEEK_MATCH_RETRY_MS);
    await failed;
    expect(api.calls).toHaveLength(2);
    await vi.advanceTimersByTimeAsync(PEEK_MATCH_RETRY_MS * 3);
    expect(api.calls).toHaveLength(2);

    api.calls = [];
    api.answers = ['fail', MATCH];
    const stop = new AbortController();
    const stopped = peekMatchAgain(['https://github.com'], stop.signal);
    const refused = expect(stopped).rejects.toThrow('no answer');
    await vi.advanceTimersByTimeAsync(1);
    stop.abort();
    await refused;
    await vi.advanceTimersByTimeAsync(PEEK_MATCH_RETRY_MS * 2);
    expect(api.calls).toHaveLength(1);
  });

  it('answers at once when the first ask works', async () => {
    api.answers = [MATCH];
    await expect(peekMatchAgain(['https://github.com'], new AbortController().signal)).resolves.toEqual(MATCH);
    expect(api.calls).toHaveLength(1);
  });
});
