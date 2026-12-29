/** `ROOT/github.json` (0600): where the agents may use GitHub. A missing or unreadable file reads as off. */

import { mkdir, readFile } from 'node:fs/promises';
import { dirname } from 'node:path';

import { writeFileAtomic } from '../paths.js';

export interface GithubSettings {
  version: 1;
  useInPersonal: boolean;
}

export function defaultGithubSettings(): GithubSettings {
  return { version: 1, useInPersonal: false };
}

export function parseGithubSettings(text: string): GithubSettings {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return defaultGithubSettings();
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return defaultGithubSettings();
  const r = raw as Record<string, unknown>;
  return r.version === 1 ? { version: 1, useInPersonal: r.useInPersonal === true } : defaultGithubSettings();
}

export async function readGithubSettings(path: string): Promise<GithubSettings> {
  try {
    return parseGithubSettings(await readFile(path, 'utf8'));
  } catch {
    return defaultGithubSettings();
  }
}

export async function writeGithubSettings(path: string, settings: GithubSettings): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  await writeFileAtomic(path, `${JSON.stringify({ version: 1, useInPersonal: settings.useInPersonal })}\n`);
}
