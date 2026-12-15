/**
 * The local inference engine's SSD state-cache limit: the saved setting the
 * desktop sidecar reads at startup, never the quota the running engine reports.
 *
 * The running engine's quota stays on `GET /api/cache`'s engine-reported
 * `stateTiers[].disk.quotaBytes`; this pair of routes only reads and writes the
 * input for the next engine start. Keeping them apart is what lets the page say
 * "saved" without presenting it as active.
 */

import {
  CacheDiskSettingError,
  CACHE_DISK_SETTING_ERROR,
  inferenceSettingsPath,
  readCacheDiskSetting,
  writeCacheDiskSetting,
  type CacheDiskSetting,
} from '@mlx-node/server/host/inference-settings';

import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

/** The file the Control Panel and the sidecar share; tests override it through the runtime. */
type CacheDiskLimitContext = Pick<MainApiContext, 'inferenceSettingsPath'>;

/** `GET /api/cache/disk-limit`. */
export async function handleCacheDiskLimitGet(ctx: CacheDiskLimitContext): Promise<CacheDiskSetting> {
  return readCacheDiskSetting(ctx.inferenceSettingsPath ?? inferenceSettingsPath());
}

/** `PUT /api/cache/disk-limit` with `{"cacheDisk":"auto" | "0" | "100G"}`. */
export async function handleCacheDiskLimitPut(ctx: CacheDiskLimitContext, req: ApiRequest): Promise<CacheDiskSetting> {
  const body = requireBody(req);
  const value =
    typeof body === 'object' && body !== null && !Array.isArray(body)
      ? (body as Record<string, unknown>).cacheDisk
      : undefined;
  if (typeof value !== 'string') throw ApiError.badRequest(CACHE_DISK_SETTING_ERROR);
  try {
    const cacheDisk = await writeCacheDiskSetting(ctx.inferenceSettingsPath ?? inferenceSettingsPath(), value);
    return { cacheDisk, problem: null };
  } catch (error) {
    // An invalid limit is the caller's mistake (400); an I/O failure is not.
    if (error instanceof CacheDiskSettingError) throw ApiError.badRequest(error.message);
    throw error;
  }
}
