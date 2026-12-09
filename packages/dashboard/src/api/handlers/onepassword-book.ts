/**
 * The Password book routes: the book, the items Add from 1Password may offer and the usernames of some of them, Add,
 * Remove and the two switches, and for API keys an item's fields, Add and Remove. Listing, the usernames, the fields
 * and Add reach 1Password through the helper MAIN starts; no reply carries a value or 1Password's own text.
 */

import { noBody } from '../../chat/route-input.js';
import {
  bookAddInput,
  bookCandidatesKind,
  bookFieldsQuery,
  bookIdParam,
  bookKeyAddInput,
  bookKeyIdParam,
  bookSettingsInput,
  bookUsernamesInput,
  type PasswordBookService,
} from '../../onepassword/book-service.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

function book(ctx: MainApiContext): PasswordBookService {
  if (ctx.passwordBook === undefined) throw new ApiError('E_UNAVAILABLE', '1Password is not available in this build.');
  return ctx.passwordBook;
}

export function handleBookState(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  noBody(req.body);
  return passwordBook.state();
}

export function handleBookCandidates(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  noBody(req.body);
  return passwordBook.candidates(bookCandidatesKind(req.query));
}

export function handleBookUsernames(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  return passwordBook.usernames(bookUsernamesInput(requireBody(req)));
}

export function handleBookAdd(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  return passwordBook.add(bookAddInput(requireBody(req)));
}

export function handleBookRemove(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  noBody(req.body);
  return passwordBook.remove(bookIdParam(req.params.id));
}

export function handleBookSettings(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  return passwordBook.settings(bookSettingsInput(requireBody(req)));
}

export function handleBookFields(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  noBody(req.body);
  const { account, vaultId, itemId } = bookFieldsQuery(req.query);
  return passwordBook.describeKey(account, vaultId, itemId);
}

export function handleBookKeyAdd(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  return passwordBook.addKey(bookKeyAddInput(requireBody(req)));
}

export function handleBookKeyRemove(ctx: MainApiContext, req: ApiRequest): unknown {
  const passwordBook = book(ctx);
  noBody(req.body);
  return passwordBook.removeKey(bookKeyIdParam(req.params.id));
}
