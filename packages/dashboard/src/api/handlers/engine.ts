/**
 * The Engine page's Start / Stop. The runtime hands the request to its `engineControl` (the desktop app posts it to
 * MAIN, which drives the supervisor) and answers at once; the new state arrives the usual way, through the
 * supervisor file on the live channel.
 */

import { noBody } from '../../chat/route-input.js';
import { deviceKindNoun } from '../../remote/types.js';
import { requireBody, type ApiRequest, type EngineAction, type MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

export const NO_ENGINE_CONTROL = 'no-engine-control';
export const REMOTE_ENGINE_ACTIVE = 'remote-engine-active';

function request(
  ctx: Pick<MainApiContext, 'engineControl' | 'remoteFeed'>,
  req: ApiRequest,
  action: EngineAction,
): unknown {
  noBody(requireBody(req));
  if (ctx.engineControl === undefined) {
    throw new ApiError('E_UNAVAILABLE', 'Only the Portato app can start or stop its engine.', NO_ENGINE_CONTROL);
  }
  const remote = ctx.remoteFeed?.current() ?? null;
  if (action === 'start' && remote?.active.mode === 'remote-engine') {
    throw new ApiError(
      'E_CONFLICT',
      `Local engine cannot be started while using a remote engine. Switch to This ${deviceKindNoun(remote.deviceKind)} first.`,
      REMOTE_ENGINE_ACTIVE,
    );
  }
  ctx.engineControl(action);
  return { requested: action };
}

export function handleEngineStart(ctx: Pick<MainApiContext, 'engineControl' | 'remoteFeed'>, req: ApiRequest): unknown {
  return request(ctx, req, 'start');
}

export function handleEngineStop(ctx: Pick<MainApiContext, 'engineControl' | 'remoteFeed'>, req: ApiRequest): unknown {
  return request(ctx, req, 'stop');
}
