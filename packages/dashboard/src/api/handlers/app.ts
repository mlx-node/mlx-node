/** The app's own routes, on the transport thread: What's new after an update (`src/whats-new.ts`). */

import { noBody } from '../../chat/route-input.js';
import type { WhatsNewStore } from '../../whats-new.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

function store(ctx: MainApiContext): WhatsNewStore {
  if (ctx.whatsNew === undefined) throw ApiError.unavailable("What's new is not available.");
  return ctx.whatsNew;
}

/** `GET /api/app/whats-new`: `{current, show, after}`. */
export function handleWhatsNew(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  noBody(req.body);
  return store(ctx).state();
}

/** `POST /api/app/whats-new/seen`: no body. The running version is seen; a newer stored one is kept. */
export function handleWhatsNewSeen(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  noBody(req.body);
  return store(ctx).markSeen();
}
