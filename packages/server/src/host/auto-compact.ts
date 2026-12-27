/**
 * The auto-compact limits of an agent on this engine, in tokens, one for each base model (`base` of a `/v1/models` row:
 * every quant of a model has the same one). The agent takes only a whole percent of a model's window, so it asks
 * `GET /v1/models?auto_compact_tokens=<tokens>:<base>`, once per limit, and each row of that base answers with its own
 * `auto_compact_threshold_percent`.
 *
 * Addon-free leaf: it is published as its own `@mlx-node/server/host` subpath for the Control Panel and its page.
 */

/** The agent's own threshold, which a limit can only lower. */
export const AUTO_COMPACT_DEFAULT_PERCENT = 85;

const QUERY = 'auto_compact_tokens';

/** Tokens by {@link autoCompactKey}. A model with no entry is on Auto. */
export type AutoCompactLimits = Readonly<Record<string, number>>;

/** Discovery groups quants without case, and the spelling it shows can change with the quants on disk. */
export function autoCompactKey(base: string): string {
  return base.toLowerCase();
}

/** The limit of a base model; null when it is on Auto. */
export function autoCompactLimit(limits: AutoCompactLimits, base: string): number | null {
  const key = autoCompactKey(base);
  return Object.hasOwn(limits, key) ? limits[key]! : null;
}

/**
 * The threshold that keeps a context of `window` tokens at or under `tokens`, rounded down; null when the agent's own
 * one comes first.
 */
export function autoCompactPercent(tokens: number, window: number): number | null {
  if (!(tokens > 0) || !(window > 0)) return null;
  const percent = Math.max(1, Math.floor((tokens * 100) / window));
  return percent < AUTO_COMPACT_DEFAULT_PERCENT ? percent : null;
}

/** The limits as the search part of a URL, `?` included; empty when there are none. */
export function autoCompactSearch(limits: AutoCompactLimits): string {
  const query = new URLSearchParams();
  for (const key of Object.keys(limits).sort()) query.append(QUERY, `${limits[key]}:${key}`);
  return query.size === 0 ? '' : `?${query}`;
}

/** The limits a request URL names. A part that is not a whole number above 0, a `:` and a name is left out. */
export function autoCompactQuery(url: string | undefined): AutoCompactLimits {
  let parts: string[];
  try {
    parts = new URL(url ?? '/', 'http://localhost').searchParams.getAll(QUERY);
  } catch {
    return {};
  }
  const limits: [string, number][] = [];
  for (const part of parts) {
    const colon = part.indexOf(':');
    const tokens = colon < 1 ? 0 : Number(part.slice(0, colon));
    const key = autoCompactKey(part.slice(colon + 1));
    if (Number.isSafeInteger(tokens) && tokens > 0 && key !== '') limits.push([key, tokens]);
  }
  return Object.fromEntries(limits);
}
