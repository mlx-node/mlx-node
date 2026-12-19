import { isAsciiDigit } from './text-scan';

/** Whether a hyphen token is a parameter-size tag (`95b`, `422b`, `a7b`, `a20b`). */
function isParamSizeToken(token: string): boolean {
  const lower = token.toLowerCase();
  if (lower.length < 2 || !lower.endsWith('b')) return false;
  const body = lower.startsWith('a') ? lower.slice(1, -1) : lower.slice(0, -1);
  if (body.length === 0) return false;
  let seenDot = false;
  let seenDigit = false;
  for (const ch of body) {
    if (ch === '.') {
      if (seenDot || !seenDigit) return false;
      seenDot = true;
    } else if (isAsciiDigit(ch)) {
      seenDigit = true;
    } else {
      return false;
    }
  }
  return seenDigit && !body.endsWith('.');
}

export interface ModelDisplayName {
  /** Short visible name (`Nemochonk-nano` for `mistralai-nemochonk-nano-95b-a7b-preview`). */
  name: string;
  /** True when the checkpoint id ends in `-preview` (surfaced via preview chrome & hover card, not the name). */
  preview: boolean;
}

/**
 * Derive the concise UI label and preview flag from a raw model id or base name.
 * Strips a trailing `-preview` token into `preview: true` and shortens verbose
 * `mistralai-nemochonk-*` checkpoint names (`Nemochonk-nano`, `Nemochonk-flash`).
 * Other non-preview names pass through verbatim.
 */
export function parseModelDisplay(raw: string): ModelDisplayName {
  const tokens = raw.split('-').filter((t) => t.length > 0);
  if (tokens.length === 0) return { name: raw, preview: false };

  let preview = false;
  if (tokens.length > 1 && tokens[tokens.length - 1]!.toLowerCase() === 'preview') {
    preview = true;
    tokens.pop();
  }

  let start = 0;
  if (tokens.length > 1 && tokens[0]!.toLowerCase() === 'mistralai') {
    start = 1;
  }
  const rest = tokens.slice(start);
  if (rest.length > 0 && rest[0]!.toLowerCase() === 'nemochonk') {
    let end = rest.length;
    while (end > 2 && isParamSizeToken(rest[end - 1]!)) {
      end -= 1;
    }
    const core = rest.slice(0, end);
    const formatted = core.map((part, index) => (index === 0 ? 'Nemochonk' : part.toLowerCase()));
    return { name: formatted.join('-'), preview };
  }

  if (preview) {
    return { name: tokens.join('-'), preview: true };
  }
  return { name: raw, preview: false };
}
