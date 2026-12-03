/**
 * The app's own routes, on the transport thread: What's new after an update (`src/whats-new.ts`) and the app's own
 * update (`src/app-update.ts`).
 */

import { readAppUpdateRequest, type AppUpdateRequest, type AppUpdateState } from '../../app-update.js';
import { noBody } from '../../chat/route-input.js';
import type { WhatsNewStore } from '../../whats-new.js';
import { requireBody, type ApiRequest, type MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

export const NO_APP_UPDATE_CONTROL = 'no-app-update-control';
/** A plain restart while answers run: the window asks the user, then sends `restart-anyway`. */
export const ANSWERS_RUNNING = 'answers-running';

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

/** `GET /api/app/update`: `{state}`, the last state MAIN posted; null before the first one and outside the desktop app. */
export function handleAppUpdate(
  ctx: Pick<MainApiContext, 'appUpdate'>,
  req: ApiRequest,
): { state: AppUpdateState | null } {
  noBody(req.body);
  return { state: ctx.appUpdate?.get() ?? null };
}

/**
 * `POST /api/app/update` `{action}`: handed to MAIN at once; the new state arrives on the live channel. A plain
 * `restart` while answers run is refused (409 `answers-running`); `restart-anyway` is the confirmed one.
 */
export function handleAppUpdateAction(
  ctx: Pick<MainApiContext, 'appUpdateControl' | 'chat'>,
  req: ApiRequest,
): { requested: AppUpdateRequest } {
  const action = readAppUpdateRequest(requireBody(req));
  if (action === null) {
    throw ApiError.badRequest('Expected {"action": "restart" | "restart-anyway" | "check" | "download" | "seen"}.');
  }
  if (ctx.appUpdateControl === undefined) {
    throw new ApiError('E_UNAVAILABLE', 'Only the Portato app can update itself.', NO_APP_UPDATE_CONTROL);
  }
  if (action === 'restart' && (ctx.chat?.busyConversations().length ?? 0) > 0) {
    throw ApiError.conflict('Answers are still running. Restarting stops them.', ANSWERS_RUNNING);
  }
  ctx.appUpdateControl(action === 'restart-anyway' ? 'restart' : action);
  return { requested: action };
}
