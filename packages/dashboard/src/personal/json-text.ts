/**
 * What the app has to know about text it sends to the chat model itself, and about the text that comes back: how many
 * characters fit a number of tokens, and where the JSON object in an answer is.
 */

/** Characters of one token in text with spaces between words: low, so a text fits a tokenizer that packs less. */
export const CHARS_PER_TOKEN = 3;
/** Chinese, Japanese and Korean text holds about one character in a token. */
export const CJK_CHARS_PER_TOKEN = 1.2;

/** Kana, ideographs and Hangul: text that is written without spaces, or whose words are one or two characters. */
export function isCjk(code: number): boolean {
  return (
    (code >= 0x3040 && code <= 0x30ff) ||
    (code >= 0x3400 && code <= 0x4dbf) ||
    (code >= 0x4e00 && code <= 0x9fff) ||
    (code >= 0xac00 && code <= 0xd7af) ||
    (code >= 0xf900 && code <= 0xfaff) ||
    (code >= 0x20000 && code <= 0x3ffff)
  );
}

/** About how many tokens a text takes: more often too many than too few. */
export function tokensOf(text: string): number {
  let cjk = 0;
  for (const ch of text) if (isCjk(ch.codePointAt(0) ?? 0)) cjk++;
  return Math.ceil(cjk / CJK_CHARS_PER_TOKEN + (text.length - cjk) / CHARS_PER_TOKEN);
}

/** How many characters of a text like `sample` fit into `tokens`. */
export function charsFor(tokens: number, sample: string): number {
  if (tokens <= 0) return 0;
  if (sample === '') return Math.floor(tokens * CHARS_PER_TOKEN);
  return Math.floor((tokens * sample.length) / Math.max(1, tokensOf(sample)));
}

/** The start of a text, in at most `tokens`, with a mark where it was cut. */
export function clipTokens(text: string, tokens: number): string {
  if (tokensOf(text) <= tokens) return text;
  let used = 0;
  let end = 0;
  for (const ch of text) {
    used += isCjk(ch.codePointAt(0) ?? 0) ? 1 / CJK_CHARS_PER_TOKEN : ch.length / CHARS_PER_TOKEN;
    if (used > tokens - 1) break;
    end += ch.length;
  }
  return `${text.slice(0, end).trimEnd()}…`;
}

/** A hostile answer of nothing but `{` must not be read again from each of them. */
const OBJECT_TRIES = 20;

/**
 * The first whole JSON object in a model's answer that `fits`, also one inside another: a code fence or a sentence
 * around it is skipped, and so is a brace that starts none. Null when there is none.
 */
export function firstJsonObject(
  text: string,
  fits: (value: Record<string, unknown>) => boolean = () => true,
): Record<string, unknown> | null {
  let start = text.indexOf('{');
  for (let tries = 0; start !== -1 && tries < OBJECT_TRIES; tries++) {
    const end = objectEnd(text, start);
    if (end !== null) {
      try {
        const value: unknown = JSON.parse(text.slice(start, end));
        // A text between two braces is an object or no JSON.
        if (fits(value as Record<string, unknown>)) return value as Record<string, unknown>;
      } catch {
        // No JSON between these braces: the next one may start it.
      }
    }
    start = text.indexOf('{', start + 1);
  }
  return null;
}

/** Whether a text is JSON objects and nothing else, also in a code fence. The last one may be cut off. */
export function isOnlyJson(text: string): boolean {
  let rest = text.replace(/```\w*/g, '').trim();
  if (rest === '') return false;
  while (rest.startsWith('{')) {
    const end = objectEnd(rest, 0);
    if (end === null) return true;
    rest = rest.slice(end).trimStart();
  }
  return rest === '';
}

/** The index after the brace that closes the one at `start`; null when the text ends first. */
function objectEnd(text: string, start: number): number | null {
  let depth = 0;
  let quoted = false;
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '\\') i++;
      else if (ch === '"') quoted = false;
    } else if (ch === '"') quoted = true;
    else if (ch === '{') depth++;
    else if (ch === '}' && --depth === 0) return i + 1;
  }
  return null;
}
