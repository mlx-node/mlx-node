// Runs after voidMarkdown(). In each HTML chunk of a compiled markdown module, the style attribute of Shiki's <pre> and
// of every token <span> inside it gets the app's variables in place of the theme colors. Only those style attributes
// change: the text of a fence, and everything outside a Shiki <pre>, stay as written.
import { OPERATOR_CHARS, PAIRS, PUNCTUATION_CHARS, RETONED, SURFACE, type SynRole } from '../data/syntax-map';

const HTML_KEY = '__html: ';
const NAMED: Record<string, string> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" };

/** Decodes the entities the highlighter writes (`&#x3C;`, `&lt;`, `&amp;` ...). An unknown one stays as written. */
function decodeEntities(text: string): string {
  let out = '';
  let at = 0;
  while (at < text.length) {
    const amp = text.indexOf('&', at);
    if (amp < 0) return out + text.slice(at);
    out += text.slice(at, amp);
    const semi = text.indexOf(';', amp);
    const name = semi > amp ? text.slice(amp + 1, semi) : '';
    let ch: string | undefined;
    if (name.startsWith('#x') || name.startsWith('#X')) ch = String.fromCodePoint(Number.parseInt(name.slice(2), 16));
    else if (name.startsWith('#')) ch = String.fromCodePoint(Number.parseInt(name.slice(1), 10));
    else ch = NAMED[name];
    if (ch === undefined || name.length === 0 || name.length > 8) {
      out += '&';
      at = amp + 1;
    } else {
      out += ch;
      at = semi + 1;
    }
  }
  return out;
}

/** The role a token of `text` takes when it holds only punctuation, or only punctuation and operators. */
function symbolRole(text: string): SynRole | undefined {
  let seen = false;
  let operator = false;
  for (const ch of decodeEntities(text)) {
    if (ch === ' ') continue;
    seen = true;
    if (PUNCTUATION_CHARS.includes(ch)) continue;
    if (OPERATOR_CHARS.includes(ch)) {
      operator = true;
      continue;
    }
    return undefined;
  }
  if (!seen) return undefined;
  return operator ? 'operator' : 'punctuation';
}

// ---------- tags and their attributes ----------

const isSpace = (ch: string | undefined) => ch === ' ' || ch === '\n' || ch === '\t' || ch === '\r' || ch === '\f';

interface Attribute {
  name: string;
  /** Where the value starts and ends in the HTML (quotes excluded); both equal the name's end when there is none. */
  start: number;
  end: number;
}

interface OpenTag {
  name: string;
  attrs: Attribute[];
  /** The index just after the tag's `>`. */
  end: number;
}

/** True when the tag `name` opens at `at` (`<pre>` or `<pre `, never `<prex`). */
function opensTag(html: string, at: number, name: string): boolean {
  if (!html.startsWith(`<${name}`, at)) return false;
  const next = html[at + name.length + 1];
  return next === '>' || next === '/' || isSpace(next);
}

/** Reads the opening tag `name` at `at`. Quoted values may hold `>`; text never holds `<` (the highlighter escapes it). */
function readOpenTag(html: string, at: number, name: string): OpenTag {
  const attrs: Attribute[] = [];
  let i = at + 1 + name.length;
  while (i < html.length) {
    while (isSpace(html[i])) i++;
    if (html[i] === '>') return { name, attrs, end: i + 1 };
    if (html[i] === '/' && html[i + 1] === '>') return { name, attrs, end: i + 2 };
    const nameStart = i;
    while (i < html.length && !isSpace(html[i]) && html[i] !== '=' && html[i] !== '>' && html[i] !== '/') i++;
    const attrName = html.slice(nameStart, i).toLowerCase();
    if (attrName === '') {
      i++;
      continue;
    }
    while (isSpace(html[i])) i++;
    if (html[i] !== '=') {
      attrs.push({ name: attrName, start: i, end: i });
      continue;
    }
    i++;
    while (isSpace(html[i])) i++;
    const quote = html[i];
    if (quote === '"' || quote === "'") {
      const close = html.indexOf(quote, i + 1);
      if (close < 0) throw new Error(`syntax-roles: an attribute of <${name}> is never closed`);
      attrs.push({ name: attrName, start: i + 1, end: close });
      i = close + 1;
    } else {
      const valueStart = i;
      while (i < html.length && !isSpace(html[i]) && html[i] !== '>') i++;
      attrs.push({ name: attrName, start: valueStart, end: i });
    }
  }
  throw new Error(`syntax-roles: <${name}> is never closed`);
}

const attr = (html: string, tag: OpenTag, name: string) => {
  const found = tag.attrs.find((entry) => entry.name === name);
  return found ? { ...found, value: html.slice(found.start, found.end) } : undefined;
};

// ---------- the style rewrite ----------

/** One `property:value` part of a style, kept as written so an unchanged style comes back byte for byte. */
interface Declaration {
  raw: string;
  property: string;
  value: string;
}

/** `color:#24292e;--shiki-dark:#e1e4e8` as declarations. A style the highlighter wrote holds no `;` inside a value. */
function declarations(style: string): Declaration[] {
  return style.split(';').map((raw) => {
    const colon = raw.indexOf(':');
    if (colon < 0) return { raw, property: raw.trim(), value: '' };
    return {
      raw,
      property: raw.slice(0, colon).trim(),
      value: raw
        .slice(colon + 1)
        .trim()
        .toLowerCase(),
    };
  });
}

const declaration = (property: string, value: string): Declaration => ({
  raw: `${property}:${value}`,
  property,
  value,
});

const write = (list: Declaration[]) => list.map((entry) => entry.raw).join(';');

/** Replaces the pair `first` + `second` with what `match` gives for their values; the rest keeps its place. */
function replacePair(
  list: Declaration[],
  first: string,
  second: string,
  match: (a: string, b: string) => Declaration[] | undefined,
): Declaration[] {
  const a = list.findIndex((entry) => entry.property === first);
  const b = list.findIndex((entry) => entry.property === second);
  if (a < 0 || b < 0) return list;
  const replacement = match(list[a]!.value, list[b]!.value);
  if (!replacement) return list;
  const out: Declaration[] = [];
  list.forEach((entry, index) => {
    if (index === a) out.push(...replacement);
    else if (index !== b) out.push(entry);
  });
  return out;
}

const colorPair = (light: string, dark: string): Declaration[] | undefined => {
  const pair = PAIRS.find((entry) => entry.light === light && entry.dark === dark);
  return pair ? [declaration('color', `var(--syn-${pair.role})`)] : undefined;
};

const surfacePair = (light: string, dark: string): Declaration[] | undefined =>
  light === SURFACE.lightBg && dark === SURFACE.darkBg
    ? [declaration('background-color', 'var(--syn-bg)'), declaration('--shiki-dark-bg', 'var(--syn-bg)')]
    : undefined;

/** The style of a Shiki <pre>: its surface pair and its text color pair. */
function preStyle(style: string): string {
  const withSurface = replacePair(declarations(style), 'background-color', '--shiki-dark-bg', surfacePair);
  return write(replacePair(withSurface, 'color', '--shiki-dark', colorPair));
}

/** The style of a token <span>: its color pair. */
function spanStyle(style: string): string {
  return write(replacePair(declarations(style), 'color', '--shiki-dark', colorPair));
}

/**
 * A number or keyword token made only of brackets and delimiters takes the punctuation role, and one that also holds
 * operators takes the operator role, as in the app. Only a span whose one attribute is that style is retoned.
 */
function retone(style: string, tag: OpenTag, text: string): string {
  if (tag.attrs.length !== 1) return style;
  for (const role of RETONED) {
    if (style !== `color:var(--syn-${role})`) continue;
    const next = symbolRole(text);
    return next ? `color:var(--syn-${next})` : style;
  }
  return style;
}

/** Rewrites the opening tag at `at` with a new style value (only those bytes change). */
function withStyle(html: string, tag: OpenTag, at: number, style: Attribute & { value: string }, next: string): string {
  return next === style.value
    ? html.slice(at, tag.end)
    : html.slice(at, style.start) + next + html.slice(style.end, tag.end);
}

/** The count of Shiki <pre> elements rewritten by the last `applySyntaxRoles` call. */
let shikiBlocks = 0;

/** Plain HTML in, plain HTML out. Text nodes are copied as they are. */
export function applySyntaxRoles(html: string): string {
  shikiBlocks = 0;
  let out = '';
  let from = 0;
  let i = 0;
  let inShiki = false;
  while (i < html.length) {
    const lt = html.indexOf('<', i);
    if (lt < 0) break;
    if (!inShiki && opensTag(html, lt, 'pre')) {
      const tag = readOpenTag(html, lt, 'pre');
      const style = attr(html, tag, 'style');
      const classes = (attr(html, tag, 'class')?.value ?? '').split(' ');
      if (classes.includes('shiki')) {
        inShiki = true;
        shikiBlocks++;
        if (style) {
          out += html.slice(from, lt) + withStyle(html, tag, lt, style, preStyle(style.value));
          from = tag.end;
        }
      }
      i = tag.end;
      continue;
    }
    if (inShiki && html.startsWith('</pre>', lt)) {
      inShiki = false;
      i = lt + '</pre>'.length;
      continue;
    }
    if (inShiki && opensTag(html, lt, 'span')) {
      const tag = readOpenTag(html, lt, 'span');
      const style = attr(html, tag, 'style');
      if (style) {
        const textEnd = html.indexOf('<', tag.end);
        const text = textEnd < 0 ? '' : html.slice(tag.end, textEnd);
        let next = spanStyle(style.value);
        if (textEnd >= 0 && html.startsWith('</span>', textEnd)) next = retone(next, tag, text);
        out += html.slice(from, lt) + withStyle(html, tag, lt, style, next);
        from = tag.end;
      }
      i = tag.end;
      continue;
    }
    i = lt + 1;
  }
  return out + html.slice(from);
}

// ---------- the compiled module ----------

/** The index of the closing quote of the JSON string literal that opens at `start`. */
function literalEnd(code: string, start: number): number {
  for (let i = start + 1; i < code.length; i++) {
    if (code[i] === '\\') i++;
    else if (code[i] === '"') return i;
  }
  throw new Error('syntax-roles: unterminated string literal');
}

/** Counts the Shiki <pre> tags written in a module's code (`<pre class=\"shiki`), real tags only. */
function shikiTagsIn(code: string): number {
  let count = 0;
  let at = code.indexOf('<pre class=\\"shiki');
  while (at >= 0) {
    count++;
    at = code.indexOf('<pre class=\\"shiki', at + 1);
  }
  return count;
}

/** Rewrites the HTML of each `__html: "..."` literal of a compiled markdown module. */
export function transformMarkdownModule(code: string, where: string): string {
  let out = '';
  let from = 0;
  let found = 0;
  while (true) {
    const key = code.indexOf(HTML_KEY, from);
    if (key < 0) break;
    const quote = key + HTML_KEY.length;
    if (code[quote] !== '"') {
      out += code.slice(from, quote);
      from = quote;
      continue;
    }
    const end = literalEnd(code, quote);
    const html = JSON.parse(code.slice(quote, end + 1)) as string;
    const next = applySyntaxRoles(html);
    found += shikiBlocks;
    out += code.slice(from, quote) + (next === html ? code.slice(quote, end + 1) : JSON.stringify(next));
    from = end + 1;
  }
  out += code.slice(from);
  // A change in the markdown compiler must not leave code blocks in the theme colors without a word.
  const written = shikiTagsIn(code);
  if (written !== found) {
    throw new Error(`syntax-roles: ${where} has ${written} code blocks, ${found} of them inside an __html string`);
  }
  return out;
}

export function syntaxRoles() {
  return {
    name: 'syntax-roles',
    enforce: 'post' as const,
    transform(code: string, id: string) {
      if (!id.endsWith('.md')) return null;
      const out = transformMarkdownModule(code, id);
      return out === code ? null : { code: out, map: null };
    },
  };
}
