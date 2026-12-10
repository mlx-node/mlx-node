/**
 * The Password book's calls that wait on 1Password. The server lets the 1Password calls of one list or one Add wait
 * `BOOK_WAIT_MS` in all (Touch ID, an approval), past the client's usual deadline, so these calls wait `BOOK_CALL_MS`:
 * the page never shows a failure while the server still works, or misses an Add that lands.
 */

import { getJson, mutate } from './api';
import { changesBook } from './book-changed';
import {
  BOOK_CALL_MS,
  type BookAddInput,
  type BookCandidates,
  type BookKeyAddInput,
  type BookKeyFields,
  type BookUsernames,
  type BookUsernamesInput,
  type PasswordBookState,
} from './onepassword-types';

/** `GET /api/onepassword/book/candidates?kind=logins`. */
export function bookCandidates(): Promise<BookCandidates> {
  return getJson<BookCandidates>('/onepassword/book/candidates?kind=logins', { timeoutMs: BOOK_CALL_MS });
}

/** `POST /api/onepassword/book/usernames`: the usernames of some logins of one account's last list. */
export function bookUsernames(input: BookUsernamesInput): Promise<BookUsernames> {
  return mutate<BookUsernames>('POST', '/onepassword/book/usernames', input, { timeoutMs: BOOK_CALL_MS });
}

/** `POST /api/onepassword/book`. */
export function addToBook(input: BookAddInput): Promise<PasswordBookState> {
  return changesBook(mutate<PasswordBookState>('POST', '/onepassword/book', input, { timeoutMs: BOOK_CALL_MS }));
}

/** `GET /api/onepassword/book/candidates?kind=keys`. */
export function bookKeyCandidates(): Promise<BookCandidates> {
  return getJson<BookCandidates>('/onepassword/book/candidates?kind=keys', { timeoutMs: BOOK_CALL_MS });
}

/** `GET /api/onepassword/book/fields`: one key item's fields. */
export function bookKeyFields(item: { account: string; vaultId: string; itemId: string }): Promise<BookKeyFields> {
  const query = new URLSearchParams({ account: item.account, vaultId: item.vaultId, itemId: item.itemId });
  return getJson<BookKeyFields>(`/onepassword/book/fields?${query.toString()}`, { timeoutMs: BOOK_CALL_MS });
}

/** `POST /api/onepassword/book/keys`. */
export function addKeyToBook(input: BookKeyAddInput): Promise<PasswordBookState> {
  return changesBook(mutate<PasswordBookState>('POST', '/onepassword/book/keys', input, { timeoutMs: BOOK_CALL_MS }));
}
