/**
 * `ROOT/work-settings.json` (0600): the app-wide Work settings. `claudeCode`: Work loads the user's Claude Code setup,
 * as `mlx agent` in a terminal does (on by default). `defaultPermissionMode`: the mode a Work conversation made from
 * the New Work screen starts in (Ask by default). `maxAnswerTokens`: the most tokens one reply may use, thinking not
 * counted; this one is for Chat too. `autoCompactTokens`: for each base model, where its conversations of any mode
 * compact (no entry: Auto). A missing or unreadable file reads as the defaults.
 */

import { readFileSync } from 'node:fs';
import { chmod, mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';

import { ANSWER_TOKENS_DEFAULT, isAnswerTokens } from './answer-tokens.js';
import { readAutoCompactLimits, type AutoCompactLimits } from './auto-compact.js';
import { writeFileAtomic } from './paths.js';
import type { PermissionMode } from './types.js';

export interface WorkSettings {
  claudeCode: boolean;
  defaultPermissionMode: PermissionMode;
  maxAnswerTokens: number;
  autoCompactTokens: AutoCompactLimits;
}

export function defaultWorkSettings(): WorkSettings {
  return {
    claudeCode: true,
    defaultPermissionMode: 'ask',
    maxAnswerTokens: ANSWER_TOKENS_DEFAULT,
    autoCompactTokens: {},
  };
}

function permissionModeOf(value: unknown): PermissionMode | null {
  return value === 'ask' || value === 'auto' || value === 'bypass' ? value : null;
}

/**
 * Only `version: 1` with a boolean `claudeCode` is read; anything else is the defaults. A missing or unknown
 * `defaultPermissionMode` reads as Ask on its own, and a missing or refused `maxAnswerTokens` or `autoCompactTokens` as
 * its default.
 */
export function parseWorkSettings(text: string): WorkSettings {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return defaultWorkSettings();
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return defaultWorkSettings();
  const r = raw as Record<string, unknown>;
  if (r.version !== 1 || typeof r.claudeCode !== 'boolean') return defaultWorkSettings();
  return {
    claudeCode: r.claudeCode,
    defaultPermissionMode: permissionModeOf(r.defaultPermissionMode) ?? 'ask',
    maxAnswerTokens: isAnswerTokens(r.maxAnswerTokens) ? r.maxAnswerTokens : ANSWER_TOKENS_DEFAULT,
    autoCompactTokens: readAutoCompactLimits(r.autoCompactTokens),
  };
}

export function readWorkSettingsSync(path: string): WorkSettings {
  try {
    return parseWorkSettings(readFileSync(path, 'utf8'));
  } catch {
    return defaultWorkSettings();
  }
}

export async function writeWorkSettings(path: string, settings: WorkSettings): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  await chmod(dirname(path), 0o700);
  const body = {
    version: 1,
    claudeCode: settings.claudeCode,
    defaultPermissionMode: settings.defaultPermissionMode,
    maxAnswerTokens: settings.maxAnswerTokens,
    autoCompactTokens: settings.autoCompactTokens,
  };
  await writeFileAtomic(path, `${JSON.stringify(body)}\n`);
}
