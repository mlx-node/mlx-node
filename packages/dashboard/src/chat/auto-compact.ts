/**
 * The Auto-compact setting: for each base model, the most tokens a conversation of Chat, Work or Personal holds before
 * the agent summarizes its older messages. A model with no limit is on Auto, the agent's own threshold. No Node
 * imports: the page imports this file as it is.
 */

import {
  AUTO_COMPACT_DEFAULT_PERCENT,
  autoCompactKey,
  autoCompactPercent,
  type AutoCompactLimits,
} from '@mlx-node/server/host/auto-compact';

export { autoCompactLimit, type AutoCompactLimits } from '@mlx-node/server/host/auto-compact';

export const AUTO_COMPACT_MIN = 16_384;
export const AUTO_COMPACT_MAX = 1_048_576;
/** The longest model name a limit is kept for: every limit is in the URL of every model call. */
export const AUTO_COMPACT_NAME_MAX = 200;

/** What the page offers, in the K of 1024 it shows windows in. */
export const AUTO_COMPACT_CHOICES: readonly number[] = [500, 400, 300, 200, 150, 100, 50].map((k) => k * 1024);

export function isAutoCompactTokens(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= AUTO_COMPACT_MIN && value <= AUTO_COMPACT_MAX;
}

export function isAutoCompactName(value: string): boolean {
  return value !== '' && value.length <= AUTO_COMPACT_NAME_MAX;
}

/** `limits` with the one of `base` set, or taken out (null: Auto). */
export function withAutoCompactLimit(
  limits: AutoCompactLimits,
  base: string,
  tokens: number | null,
): AutoCompactLimits {
  const key = autoCompactKey(base);
  const others = Object.entries(limits).filter(([name]) => name !== key);
  return Object.fromEntries(tokens === null ? others : [...others, [key, tokens]]);
}

export function sameAutoCompactLimits(a: AutoCompactLimits, b: AutoCompactLimits): boolean {
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((key) => Object.hasOwn(b, key) && a[key] === b[key]);
}

/** The limits a settings file holds; an entry that is not a limit is left out. */
export function readAutoCompactLimits(value: unknown): AutoCompactLimits {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return {};
  return Object.fromEntries(
    Object.entries(value).flatMap(([name, tokens]) =>
      isAutoCompactName(name) && isAutoCompactTokens(tokens) ? [[autoCompactKey(name), tokens]] : [],
    ),
  );
}

/** Where a conversation compacts under a limit, as a percent of its model's window (null: not known). */
export function compactsAtPercent(tokens: number | null, window: number | null): number {
  const percent = tokens === null || window === null ? null : autoCompactPercent(tokens, window);
  return percent ?? AUTO_COMPACT_DEFAULT_PERCENT;
}
