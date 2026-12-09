/**
 * The Peek sign-in routes: which Password book logins may fill a page, search over every login 1Password lists, the
 * fill, Cancel, Clear and Open in 1Password, and the save offer with Save, Update, Make, Not now and Never, which go
 * through MAIN to its coordinator; and the Passkey chip of a site that asked for a passkey, which stays here. No reply carries a value or 1Password's own text: a fill answers the parts it filled
 * or a code, and a save the vault it went to.
 */

import { noBody } from '../../chat/route-input.js';
import {
  peekClearInput,
  peekFillInput,
  peekGuestInput,
  peekHoldInput,
  peekMakeInput,
  peekMatchInput,
  peekPasskeySeenInput,
  peekSaveInput,
  peekSearchInput,
  peekUpdateInput,
  type PeekService,
} from '../../onepassword/peek-service.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

function peek(ctx: MainApiContext): PeekService {
  if (ctx.peek === undefined) throw new ApiError('E_UNAVAILABLE', '1Password is not available in this build.');
  return ctx.peek;
}

export function handlePeekMatch(ctx: MainApiContext, req: ApiRequest): unknown {
  const service = peek(ctx);
  return service.matchLogins(peekMatchInput(requireBody(req)));
}

/** The call's signal ends the fill: a page whose connection was retired (a switch to Remote Control) cannot Cancel. */
export function handlePeekFill(ctx: MainApiContext, req: ApiRequest): unknown {
  const service = peek(ctx);
  return service.fill(peekFillInput(requireBody(req)), 'person', req.signal);
}

export async function handlePeekCancel(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  const service = peek(ctx);
  await service.cancel(peekGuestInput(requireBody(req)));
  return {};
}

export async function handlePeekClear(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  const service = peek(ctx);
  const { guest, cancelled } = peekClearInput(requireBody(req));
  await (cancelled ? service.clearCancelled(guest) : service.clear(guest));
  return {};
}

export function handlePeekSearch(ctx: MainApiContext, req: ApiRequest): unknown {
  const service = peek(ctx);
  noBody(req.body);
  const { query, origin } = peekSearchInput(req.query);
  return service.searchLogins(query, origin);
}

export async function handlePeekOpenOnePassword(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  const service = peek(ctx);
  noBody(requireBody(req));
  await service.openOnePassword();
  return {};
}

export function handlePeekOffer(ctx: MainApiContext, req: ApiRequest): unknown {
  const service = peek(ctx);
  return service.offer(peekGuestInput(requireBody(req)));
}

export function handlePeekSave(ctx: MainApiContext, req: ApiRequest): unknown {
  const service = peek(ctx);
  return service.save(peekSaveInput(requireBody(req)));
}

export function handlePeekUpdate(ctx: MainApiContext, req: ApiRequest): unknown {
  const service = peek(ctx);
  return service.update(peekUpdateInput(requireBody(req)));
}

/** As for the fill: the call's signal keeps the made password from the frame; 1Password keeps what it saved. */
export function handlePeekMake(ctx: MainApiContext, req: ApiRequest): unknown {
  const service = peek(ctx);
  return service.make(peekMakeInput(requireBody(req)), req.signal);
}

export async function handlePeekNotNow(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  const service = peek(ctx);
  await service.notNow(peekHoldInput(requireBody(req)));
  return {};
}

export async function handlePeekNever(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  const service = peek(ctx);
  await service.never(peekHoldInput(requireBody(req)));
  return {};
}

export async function handlePeekPasskeySeen(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  const service = peek(ctx);
  await service.passkeySeen(peekPasskeySeenInput(requireBody(req)));
  return {};
}
