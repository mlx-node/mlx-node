/**
 * The desktop app's shared inference settings, at
 * `~/.mlx-node/desktop/inference-settings.json`:
 * `{"version":1,"cacheDisk":"auto","standby":false}`.
 *
 * `cacheDisk` is the local inference engine's SSD state-cache limit in the
 * native `--max-cache-disk` text: `'auto'` (the host's own default), `'0'` (off),
 * or a size such as `'100G'`. The Control Panel writes it and the desktop
 * inference sidecar reads it at startup, so one saved value survives both
 * restarts without an environment variable.
 *
 * `standby` keeps the chat model in memory while nobody uses it (`standby.ts`); absent is off. The sidecar reads it at
 * startup, and the Control Panel also tells a running engine.
 *
 * A missing file is the default and no error. A file that exists but cannot be
 * read, parsed, or validated falls back to `'auto'` and says why: falling back
 * silently would make a hand-edit or a half-written file look like a user who
 * chose `auto`. The readers never throw. The writer validates and throws a
 * {@link CacheDiskSettingError} before touching the file, for the API to turn
 * into a 400; any other write error is an I/O failure.
 *
 * Addon-free leaf: it is published as its own `@mlx-node/server/host` subpath
 * so the sidecar and the Control Panel can read the setting without
 * `@mlx-node/server/host`'s `@mlx-node/lm` import.
 */

import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';

import { parseMaxCacheDisk } from './cache-disk.js';
import { resolveMlxNodeHome } from './paths.js';

export const CACHE_DISK_SETTING_ERROR = 'Cache disk limit must be auto, 0 to turn it off, or a size such as 16G';

/** The default limit: the host's own `auto`. Never a fixed byte budget. */
export const DEFAULT_CACHE_DISK = 'auto';

/** The one invalid-input error, kept apart from an I/O failure. */
export class CacheDiskSettingError extends Error {
  constructor(message: string = CACHE_DISK_SETTING_ERROR) {
    super(message);
    this.name = 'CacheDiskSettingError';
  }
}

/** Where the desktop's Control Panel and inference sidecar share engine settings. */
export function inferenceSettingsPath(): string {
  return join(resolveMlxNodeHome(), 'desktop', 'inference-settings.json');
}

/**
 * Validate a user-entered limit and return the text to persist. `auto` and `0`
 * are canonicalized; a size keeps its unit spelling (`100G`, `2.5G`), trimmed
 * and upper-cased, because the stored value is also what the page shows back.
 */
export function normalizeCacheDiskSetting(value: string): string {
  let parsed: string;
  try {
    parsed = parseMaxCacheDisk(value);
  } catch {
    throw new CacheDiskSettingError();
  }
  if (parsed === 'auto') return 'auto';
  if (parsed === '0') return '0';
  return value.trim().toUpperCase();
}

/** What a read found: the setting, and why it is `auto` when a file could not be used. */
export interface CacheDiskSetting {
  /** Always valid for `parseMaxCacheDisk`: `auto`, `0`, or a size such as `100G`. */
  cacheDisk: string;
  /** Null when the file was absent or valid; otherwise why the value fell back to `auto`. */
  problem: string | null;
}

interface InferenceSettings extends CacheDiskSetting {
  standby: boolean;
}

function fallback(problem: string | null, standby = false): InferenceSettings {
  return { cacheDisk: DEFAULT_CACHE_DISK, standby, problem };
}

function reasonOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Interpret one file body. Only a version-1 object with a valid `cacheDisk` is the setting. */
function parseSettingsText(text: string, path: string): InferenceSettings {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (error) {
    return fallback(`${path} is not valid JSON: ${reasonOf(error)}`);
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return fallback(`${path} must hold a JSON object`);
  }
  const fields = raw as Record<string, unknown>;
  if (fields.version !== 1) return fallback(`${path} has an unsupported version`);
  const standby = fields.standby === true;
  if (typeof fields.cacheDisk !== 'string') return fallback(`${path} has no cacheDisk string`, standby);
  try {
    return { cacheDisk: normalizeCacheDiskSetting(fields.cacheDisk), standby, problem: null };
  } catch (error) {
    return fallback(`${path}: ${reasonOf(error)}`, standby);
  }
}

function readSync(path: string): InferenceSettings {
  let text: string;
  try {
    text = readFileSync(path, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return fallback(null);
    }
    return fallback(`Could not read ${path}: ${reasonOf(error)}`);
  }
  return parseSettingsText(text, path);
}

async function read(path: string): Promise<InferenceSettings> {
  let text: string;
  try {
    text = await readFile(path, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return fallback(null);
    }
    return fallback(`Could not read ${path}: ${reasonOf(error)}`);
  }
  return parseSettingsText(text, path);
}

/**
 * Read the shared setting without throwing. A missing file is `auto` with no
 * problem; a file that cannot be read or used is `auto` with the reason.
 */
export function readCacheDiskSettingSync(path: string = inferenceSettingsPath()): CacheDiskSetting {
  const { cacheDisk, problem } = readSync(path);
  return { cacheDisk, problem };
}

/** Async form for the Control Panel API, which must not block its thread on a file read. */
export async function readCacheDiskSetting(path: string = inferenceSettingsPath()): Promise<CacheDiskSetting> {
  const { cacheDisk, problem } = await read(path);
  return { cacheDisk, problem };
}

/** Whether Standby is on. A file that cannot be read is off. */
export function readStandbySettingSync(path: string = inferenceSettingsPath()): boolean {
  return readSync(path).standby;
}

/** Async form for the Control Panel API. */
export async function readStandbySetting(path: string = inferenceSettingsPath()): Promise<boolean> {
  return (await read(path)).standby;
}

/** One write at a time: each one keeps the other setting as it is then. */
let writing: Promise<unknown> = Promise.resolve();

function update(path: string, change: Partial<Pick<InferenceSettings, 'cacheDisk' | 'standby'>>): Promise<void> {
  const write = writing.then(async () => {
    const { cacheDisk, standby } = { ...(await read(path)), ...change };
    await mkdir(dirname(path), { recursive: true, mode: 0o700 });
    const temp = `${path}.${randomUUID()}.tmp`;
    try {
      await writeFile(temp, `${JSON.stringify({ version: 1, cacheDisk, standby })}\n`, { mode: 0o600, flag: 'wx' });
      await rename(temp, path);
    } finally {
      await unlink(temp).catch(() => {});
    }
  });
  writing = write.catch(() => undefined);
  return write;
}

/** Atomically saves whether Standby is on. */
export function writeStandbySetting(path: string, standby: boolean): Promise<void> {
  return update(path, { standby });
}

/**
 * Validate and atomically save the shared setting. Returns the normalized value
 * that was written. Throws {@link CacheDiskSettingError} before touching the
 * file when the input is invalid.
 */
export async function writeCacheDiskSetting(path: string, value: string): Promise<string> {
  const cacheDisk = normalizeCacheDiskSetting(value);
  await update(path, { cacheDisk });
  return cacheDisk;
}
