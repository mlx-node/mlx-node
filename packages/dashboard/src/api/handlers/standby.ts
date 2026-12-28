/**
 * The Engine page's Standby switch: the engine keeps the chat model in memory while nobody uses it. The setting is in
 * the shared settings file, which each engine start reads, and an engine that runs now is told at once.
 */

import {
  inferenceSettingsPath,
  readStandbySetting,
  writeStandbySetting,
} from '@mlx-node/server/host/inference-settings';

import { setStandby, STANDBY_MAX_MS } from '../../chat/agent/select-model.js';
import { requireBody, type ApiRequest, type MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

type StandbyContext = Pick<MainApiContext, 'inferenceSettingsPath' | 'dictationEndpoint' | 'remoteFeed'>;

/** `GET /api/engine/standby`. */
export async function handleStandbyGet(ctx: StandbyContext): Promise<{ on: boolean }> {
  return { on: await readStandbySetting(ctx.inferenceSettingsPath ?? inferenceSettingsPath()) };
}

/** `PUT /api/engine/standby` with `{"on": true | false}`. */
export async function handleStandbyPut(ctx: StandbyContext, req: ApiRequest): Promise<{ on: boolean }> {
  const body = requireBody(req);
  const on =
    typeof body === 'object' && body !== null && !Array.isArray(body)
      ? (body as Record<string, unknown>).on
      : undefined;
  if (typeof on !== 'boolean') throw ApiError.badRequest('"on" must be true or false');
  await writeStandbySetting(ctx.inferenceSettingsPath ?? inferenceSettingsPath(), on);
  // With a Remote Engine the endpoint is another device's engine, and this device's engine is off.
  if (ctx.remoteFeed?.current()?.active.mode !== 'remote-engine') {
    const endpoint = (await ctx.dictationEndpoint?.()) ?? null;
    // An engine that is just starting has no endpoint yet, and it reads the file.
    if (endpoint !== null) await setStandby(endpoint, on, { maxMs: STANDBY_MAX_MS });
  }
  return { on };
}
