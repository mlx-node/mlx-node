/**
 * `ROOT/last-model.json`: the model of the last message that reached an agent, in either mode. Every client of this
 * computer starts a new conversation on it while no model is in memory, also after an app restart. A model id only.
 */

import { readFileSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';

import { writeFileAtomic } from './paths.js';

/** The file's model when it is valid; anything else (missing, broken, wrong shape) reads as none. */
export function parseLastModel(text: string): string | null {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof raw !== 'object' || raw === null) return null;
  const { version, modelId } = raw as { version?: unknown; modelId?: unknown };
  return version === 1 && typeof modelId === 'string' && modelId !== '' ? modelId : null;
}

export function readLastModelSync(path: string): string | null {
  try {
    return parseLastModel(readFileSync(path, 'utf8'));
  } catch {
    return null;
  }
}

/** Temp file and rename, mode 0600. */
export async function writeLastModel(path: string, modelId: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  await writeFileAtomic(path, `${JSON.stringify({ version: 1, modelId })}\n`);
}
