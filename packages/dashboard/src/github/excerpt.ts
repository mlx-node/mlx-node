/**
 * The start of a GitHub description (Markdown with HTML) as one line of plain text, read by a hand-written scanner:
 * comments, code fences, tags, block markers, emphasis and link targets go; link and image words stay.
 */

/** UTF-16 units of an excerpt, the `…` included. */
export const EXCERPT_MAX = 300;
/** The most of a description `gh` hands over (the `--jq` cut); the scan never reads past it. */
export const EXCERPT_SOURCE_MAX = 4000;

/** Tags whose removal joins the words around them; any other tag reads as a space. */
const INLINE_TAGS = new Set([
  'a',
  'b',
  'i',
  'em',
  'strong',
  'code',
  'span',
  'sub',
  'sup',
  'kbd',
  'ins',
  'del',
  's',
  'u',
]);
const ENTITIES: ReadonlyMap<string, string> = new Map([
  ['amp', '&'],
  ['lt', '<'],
  ['gt', '>'],
  ['quot', '"'],
  ['apos', "'"],
  ['nbsp', ' '],
]);
const TRAILERS = ['co-authored-by:', 'signed-off-by:', 'reviewed-by:', 'acked-by:', 'change-id:'];
const ESCAPABLE = '\\`*_{}[]()#+-.!|<>~';
/** How far a `<` looks for its `>`, and a `&` for its `;`. */
const TAG_REACH = 400;
const ENTITY_REACH = 10;

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function isLetter(code: number): boolean {
  return (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function isWordCode(code: number): boolean {
  return isDigit(code) || isLetter(code) || code > 0x7f;
}

function isSpace(ch: string | undefined): boolean {
  return ch === ' ' || ch === '\t';
}

/** The text without `<!-- … -->`; a comment with no end runs to the end. */
function withoutComments(text: string): string {
  let out = '';
  let at = 0;
  for (;;) {
    const open = text.indexOf('<!--', at);
    if (open === -1) return out + text.slice(at);
    out += `${text.slice(at, open)} `;
    const close = text.indexOf('-->', open + 4);
    if (close === -1) return out;
    at = close + 3;
  }
}

/** A line of only `ch` (at least 3) and spaces: a rule or a setext underline. */
function isRuleOf(line: string, ch: string): boolean {
  let count = 0;
  for (const c of line) {
    if (c === ch) count += 1;
    else if (!isSpace(c)) return false;
  }
  return count >= 3;
}

/** A table's `|---|:--:|` row. */
function isTableRule(line: string): boolean {
  let dash = false;
  for (const c of line) {
    if (c === '-') dash = true;
    else if (c !== '|' && c !== ':' && !isSpace(c)) return false;
  }
  return dash && line.includes('|');
}

/** The line after its quote, heading, list and task markers. */
function lineBody(raw: string): string {
  let line = raw.trim();
  for (;;) {
    const before = line;
    if (line.startsWith('>')) line = line.slice(1).trimStart();
    let hashes = 0;
    while (hashes < line.length && line[hashes] === '#') hashes += 1;
    if (hashes >= 1 && hashes <= 6 && (hashes === line.length || isSpace(line[hashes]))) {
      line = line.slice(hashes).trimStart();
    }
    if ((line[0] === '-' || line[0] === '*' || line[0] === '+') && isSpace(line[1])) line = line.slice(2).trimStart();
    let digits = 0;
    while (digits < line.length && digits < 9 && isDigit(line.charCodeAt(digits))) digits += 1;
    if (digits > 0 && (line[digits] === '.' || line[digits] === ')') && isSpace(line[digits + 1])) {
      line = line.slice(digits + 2).trimStart();
    }
    if (line[0] === '[' && line[2] === ']' && ' xX'.includes(line[1] ?? '') && isSpace(line[3])) {
      line = line.slice(4).trimStart();
    }
    if (line === before) return line;
  }
}

function isTrailer(line: string): boolean {
  const lower = line.toLowerCase();
  return TRAILERS.some((trailer) => lower.startsWith(trailer));
}

/** The lines that carry words, fences and their code dropped, joined by `\n`. */
function blockText(text: string): string {
  const kept: string[] = [];
  let fence = '';
  for (const raw of text.split('\n')) {
    const trimmed = raw.trim();
    if (fence !== '') {
      if (trimmed.startsWith(fence)) fence = '';
      continue;
    }
    if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
      fence = trimmed.slice(0, 3);
      continue;
    }
    if (isRuleOf(trimmed, '-') || isRuleOf(trimmed, '*') || isRuleOf(trimmed, '_') || isRuleOf(trimmed, '=')) continue;
    if (isTableRule(trimmed) || isTrailer(trimmed)) continue;
    kept.push(lineBody(trimmed).replaceAll('|', ' '));
  }
  return kept.join('\n');
}

/** The index of the bracket that closes the one at `open`, or -1. */
function closing(text: string, open: number, left: string, right: string): number {
  let depth = 0;
  for (let i = open; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === '\\') {
      i += 1;
    } else if (ch === left) {
      depth += 1;
    } else if (ch === right) {
      depth -= 1;
      if (depth === 0) return i;
    } else if (ch === '\n' && text[i + 1] === '\n') {
      return -1;
    }
  }
  return -1;
}

/** The name of the tag `<…>` holds (`a` of `</a href>`), lower-cased; '' for none. */
function tagName(inner: string): string {
  const start = inner.startsWith('/') ? 1 : 0;
  let end = start;
  while (end < inner.length && (isLetter(inner.charCodeAt(end)) || isDigit(inner.charCodeAt(end)))) end += 1;
  return inner.slice(start, end).toLowerCase();
}

/** `&amp;`, `&#39;`, `&#x27;` at `at` as its character and its length; null for any other `&`. */
function entityAt(text: string, at: number): [string, number] | null {
  const end = text.indexOf(';', at + 1);
  if (end === -1 || end - at > ENTITY_REACH) return null;
  const body = text.slice(at + 1, end);
  const named = ENTITIES.get(body);
  if (named !== undefined) return [named, end - at + 1];
  if (!body.startsWith('#')) return null;
  const hex = body[1] === 'x' || body[1] === 'X';
  const digits = body.slice(hex ? 2 : 1);
  if (digits === '') return null;
  for (let i = 0; i < digits.length; i += 1) {
    const code = digits.charCodeAt(i);
    const ok = isDigit(code) || (hex && ((code >= 0x41 && code <= 0x46) || (code >= 0x61 && code <= 0x66)));
    if (!ok) return null;
  }
  const point = Number.parseInt(digits, hex ? 16 : 10);
  if (!Number.isFinite(point) || point < 0x20 || point > 0x10ffff || (point >= 0xd800 && point <= 0xdfff)) return null;
  return [String.fromCodePoint(point), end - at + 1];
}

/** Inline Markdown and HTML of `text` as plain words. */
function inlineText(text: string): string {
  let out = '';
  let i = 0;
  while (i < text.length) {
    const ch = text[i]!;
    if (ch === '\\' && i + 1 < text.length && ESCAPABLE.includes(text[i + 1]!)) {
      out += text[i + 1];
      i += 2;
      continue;
    }
    const image = ch === '!' && text[i + 1] === '[';
    if (ch === '[' || image) {
      const open = image ? i + 1 : i;
      const close = closing(text, open, '[', ']');
      if (close !== -1) {
        const after = text[close + 1];
        const target =
          after === '(' ? closing(text, close + 1, '(', ')') : after === '[' ? closing(text, close + 1, '[', ']') : -1;
        if (target !== -1) {
          out += inlineText(text.slice(open + 1, close));
          i = target + 1;
          continue;
        }
      }
    }
    if (ch === '<') {
      const close = text.indexOf('>', i + 1);
      if (close !== -1 && close - i <= TAG_REACH) {
        const inner = text.slice(i + 1, close);
        if (inner.startsWith('http://') || inner.startsWith('https://') || inner.startsWith('mailto:')) {
          out += inner;
          i = close + 1;
          continue;
        }
        const name = tagName(inner);
        if (name !== '' && isLetter(name.charCodeAt(0))) {
          out += INLINE_TAGS.has(name) ? '' : ' ';
          i = close + 1;
          continue;
        }
      }
    }
    if (ch === '&') {
      const entity = entityAt(text, i);
      if (entity !== null) {
        out += entity[0];
        i += entity[1];
        continue;
      }
    }
    if (ch === '`' || ch === '*') {
      i += 1;
      continue;
    }
    if (ch === '~' && text[i + 1] === '~') {
      i += 2;
      continue;
    }
    if (ch === '_') {
      const inWord =
        i > 0 && i + 1 < text.length && isWordCode(text.charCodeAt(i - 1)) && isWordCode(text.charCodeAt(i + 1));
      if (!inWord) {
        i += 1;
        continue;
      }
    }
    out += ch;
    i += 1;
  }
  return out;
}

/** Runs of whitespace and control characters as one space, none at either end. */
function oneLine(text: string): string {
  let out = '';
  let space = false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code <= 0x20 || code === 0x7f || code === 0xa0 || (code >= 0x80 && code <= 0x9f)) {
      space = out !== '';
      continue;
    }
    if (space) out += ' ';
    space = false;
    out += text[i];
  }
  return out;
}

/** At most `max` units: cut at the last space in the final fifth when there is one, never inside a pair, then `…`. */
function cut(text: string, max: number): string {
  if (text.length <= max) return text;
  let end = max - 1;
  const high = text.charCodeAt(end - 1);
  if (high >= 0xd800 && high <= 0xdbff) end -= 1;
  const space = text.lastIndexOf(' ', end);
  if (space > end - Math.floor(max / 5)) end = space;
  return `${text.slice(0, end).trimEnd()}…`;
}

/** The plain-text excerpt of a description, or null when it holds no words. */
export function plainExcerpt(value: unknown, max: number = EXCERPT_MAX): string | null {
  if (typeof value !== 'string') return null;
  const source = value.length > EXCERPT_SOURCE_MAX ? value.slice(0, EXCERPT_SOURCE_MAX) : value;
  const lines = withoutComments(source.replaceAll('\r\n', '\n').replaceAll('\r', '\n'));
  const text = oneLine(inlineText(blockText(lines)));
  return text === '' ? null : cut(text, max);
}
