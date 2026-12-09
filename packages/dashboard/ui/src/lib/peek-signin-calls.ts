/**
 * The Peek sign-in routes the page calls. A fill, a save, an update and a make may wait for Touch ID, so each waits
 * past MAIN's own wait (`PEEK_FILL_CALL_MS`; `PEEK_SAVE_CALL_MS` for a save, which MAIN waits out to 1Password's
 * answer): the page never shows a failure while MAIN still works. A search may list every account first, which may
 * ask for an approval too, so it waits `BOOK_CALL_MS`.
 */

import { getJson, mutate } from './api';
import { changesBook } from './book-changed';
import { BOOK_CALL_MS, type OnePasswordState, type PasswordBookState } from './onepassword-types';
import { PEEK_FILL_CALL_MS, PEEK_SAVE_CALL_MS } from './peek-signin-view';
import type {
  PeekFillInput,
  PeekFillResult,
  PeekHoldInput,
  PeekMakeInput,
  PeekMakeResult,
  PeekMatch,
  PeekOffer,
  PeekPasskeySeenInput,
  PeekSaveInput,
  PeekSaveResult,
  PeekSearch,
  PeekUpdateInput,
} from './peek-types';

/** `POST /api/onepassword/peek/match`. */
export function peekMatch(origins: string[]): Promise<PeekMatch> {
  return mutate<PeekMatch>('POST', '/onepassword/peek/match', { origins });
}

/** A failed match is asked once more after this pause: a Control Panel that restarts answers again by then. */
export const PEEK_MATCH_RETRY_MS = 2_000;

/** {@link peekMatch}, asked once more after {@link PEEK_MATCH_RETRY_MS} when it fails. A stop asks nothing more. */
export function peekMatchAgain(origins: string[], stop: AbortSignal): Promise<PeekMatch> {
  return peekMatch(origins).catch(
    (error: unknown) =>
      new Promise<PeekMatch>((resolve, reject) => {
        if (stop.aborted) return reject(error);
        const onStop = (): void => {
          clearTimeout(timer);
          reject(error);
        };
        const timer = setTimeout(() => {
          stop.removeEventListener('abort', onStop);
          peekMatch(origins).then(resolve, reject);
        }, PEEK_MATCH_RETRY_MS);
        stop.addEventListener('abort', onStop, { once: true });
      }),
  );
}

/** `POST /api/onepassword/peek/fill`. */
export function peekFill(input: PeekFillInput): Promise<PeekFillResult> {
  return mutate<PeekFillResult>('POST', '/onepassword/peek/fill', input, { timeoutMs: PEEK_FILL_CALL_MS });
}

/** `POST /api/onepassword/peek/cancel`. */
export function peekCancel(guest: number): Promise<unknown> {
  return mutate<unknown>('POST', '/onepassword/peek/cancel', { guest });
}

/** `POST /api/onepassword/peek/clear`. */
export function peekClear(guest: number): Promise<unknown> {
  return mutate<unknown>('POST', '/onepassword/peek/clear', { guest });
}

/**
 * `POST /api/onepassword/peek/clear` for a fill MAIN filled before the page's Cancel came: MAIN empties that fill only
 * while nothing came after it.
 */
export function peekClearCancelled(guest: number): Promise<unknown> {
  return mutate<unknown>('POST', '/onepassword/peek/clear', { guest, cancelled: true });
}

/** `GET /api/onepassword/peek/search?q=&origin=`. */
export function peekSearch(query: string, origin: string): Promise<PeekSearch> {
  const params = new URLSearchParams({ q: query, origin });
  return getJson<PeekSearch>(`/onepassword/peek/search?${params.toString()}`, { timeoutMs: BOOK_CALL_MS });
}

/** `POST /api/onepassword/peek/open-1password`. */
export function peekOpenOnePassword(): Promise<unknown> {
  return mutate<unknown>('POST', '/onepassword/peek/open-1password', {});
}

/** `DELETE /api/onepassword/book/:id`. */
export function removeFromBook(id: string): Promise<PasswordBookState> {
  return changesBook(mutate<PasswordBookState>('DELETE', `/onepassword/book/${encodeURIComponent(id)}`));
}

/** `POST /api/onepassword/peek/offer`: what to offer for the login MAIN holds for the page. */
export function peekOffer(guest: number): Promise<PeekOffer> {
  return mutate<PeekOffer>('POST', '/onepassword/peek/offer', { guest });
}

/** `POST /api/onepassword/peek/save`. */
export function peekSave(input: PeekSaveInput): Promise<PeekSaveResult> {
  return changesBook(mutate<PeekSaveResult>('POST', '/onepassword/peek/save', input, { timeoutMs: PEEK_SAVE_CALL_MS }));
}

/** `POST /api/onepassword/peek/update`. */
export function peekUpdate(input: PeekUpdateInput): Promise<PeekSaveResult> {
  return changesBook(
    mutate<PeekSaveResult>('POST', '/onepassword/peek/update', input, { timeoutMs: PEEK_SAVE_CALL_MS }),
  );
}

/** `POST /api/onepassword/peek/make`. */
export function peekMake(input: PeekMakeInput): Promise<PeekMakeResult> {
  return changesBook(mutate<PeekMakeResult>('POST', '/onepassword/peek/make', input, { timeoutMs: PEEK_SAVE_CALL_MS }));
}

/** `POST /api/onepassword/peek/not-now`. */
export function peekNotNow(input: PeekHoldInput): Promise<unknown> {
  return mutate<unknown>('POST', '/onepassword/peek/not-now', input);
}

/** `POST /api/onepassword/peek/never`. */
export function peekNever(input: PeekHoldInput): Promise<unknown> {
  return mutate<unknown>('POST', '/onepassword/peek/never', input);
}

/** `POST /api/onepassword/peek/passkey-seen`: the page at `origin` asked for a passkey. */
export function peekPasskeySeen(origin: string): Promise<unknown> {
  const input: PeekPasskeySeenInput = { origin };
  return changesBook(mutate<unknown>('POST', '/onepassword/peek/passkey-seen', input));
}

/** The saved 1Password accounts (`GET /api/onepassword`), which name the vaults and pick where Make saves. */
export function onePasswordAccounts(): Promise<OnePasswordState['accounts']> {
  return getJson<OnePasswordState>('/onepassword').then((state) => state.accounts);
}
