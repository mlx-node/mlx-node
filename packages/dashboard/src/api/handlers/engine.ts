/**
 * The Engine page's Start / Stop. The runtime hands the request to its `engineControl` (the desktop app posts it to
 * MAIN, which drives the supervisor) and answers at once; the new state arrives the usual way, through the
 * supervisor file on the live channel.
 */

import { noBody } from '../../chat/route-input.js';
import { requireBody, type ApiRequest, type EngineAction, type MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

export const NO_ENGINE_CONTROL = 'no-engine-control';

function request(ctx: Pick<MainApiContext, 'engineControl'>, req: ApiRequest, action: EngineAction): unknown {
  noBody(requireBody(req));
  if (ctx.engineControl === undefined) {
    throw new ApiError('E_UNAVAILABLE', 'Only the Portato app can start or stop its engine.', NO_ENGINE_CONTROL);
  }
  ctx.engineControl(action);
  return { requested: action };
}

export function handleEngineStart(ctx: Pick<MainApiContext, 'engineControl'>, req: ApiRequest): unknown {
  return request(ctx, req, 'start');
}

export function handleEngineStop(ctx: Pick<MainApiContext, 'engineControl'>, req: ApiRequest): unknown {
  return request(ctx, req, 'stop');
}
