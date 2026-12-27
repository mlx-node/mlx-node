// Adapted from Voxt internal/compose/answer*.go and internal/llm/client.go (Apache-2.0, see ../../NOTICE).
import { fold, isSpace } from './characters.js';

const SENTENCE_ENDS = '。！？!?.';
const QUOTES = [
  ['"', '"'],
  ['“', '”'],
  ['「', '」'],
] as const;
/** Quotes around the user's own text, which its translation keeps in the form of its own language. */
const SOURCE_QUOTES = [
  ...QUOTES,
  ['„', '“'],
  ['„', '”'],
  ['”', '”'],
  ['«', '»'],
  ['»', '«'],
  ['『', '』'],
  ['《', '》'],
  ['‘', '’'],
  ["'", "'"],
] as const;

/** The tags around the user's texts in a Rewrite request. */
const REWRITE_TAGS = ['selected_text', 'typed_text', 'instruction'];

export interface ReplyContext {
  /** The text the answer replaces. */
  source: string;
  /** Every text of the user in the request. A tag found here is the user's own and stays. */
  sent?: readonly string[];
  /** A dictation clean-up, whose contract asks for <output> tags. A custom prompt owns the form of its answer. */
  dictation?: 'built-in' | 'custom';
  /** An answer to an instruction, which may ask for quotes or for HTML with its own <output> element. */
  rewrite?: boolean;
}

/** The answer without what a model writes around it: thinking, echoed tags, a preamble, outer quotes. */
export function cleanReply(reply: string, { source, sent = [source], dictation, rewrite }: ReplyContext): string {
  let text = withoutThinking(reply, source).trim();
  if (dictation) text = taggedOutput(text, source) ?? (dictation === 'custom' ? text : cleanedSpan(text, source));
  if (rewrite) return withoutEchoedTags(text, sent, REWRITE_TAGS);
  return withoutQuotes(withoutEchoedTags(text, sent, ['output', 'input']), source);
}

/** A leading block of thoughts; one that never closed was cut off before the answer. */
function withoutThinking(reply: string, source: string): string {
  const text = reply.trimStart();
  if (!text.startsWith('<think>') || source.trimStart().startsWith('<think>')) return reply;
  const end = text.indexOf('</think>');
  return end < 0 ? '' : text.slice(end + '</think>'.length);
}

/** What stands between the <output> tags; undefined when the answer has none. */
function taggedOutput(text: string, source: string): string | undefined {
  const open = '<output>';
  const close = '</output>';
  const start = text.indexOf(open);
  if (!source.includes(open)) {
    if (start < 0) return undefined;
    // With a closing tag in the source, only the last one can be the model's.
    const end = source.includes(close) ? text.lastIndexOf(close) : text.indexOf(close, start);
    return text.slice(start + open.length, end < start ? undefined : end).trim();
  }
  if (start !== 0 || !text.endsWith(close)) return text;
  // The user's own text may open and close with the tags too: only a pair around all of it is the model's.
  const inner = text.slice(open.length, -close.length);
  let depth = 1;
  for (let at = 0; ;) {
    const nextOpen = inner.indexOf(open, at);
    const nextClose = inner.indexOf(close, at);
    if (nextClose >= 0 && (nextOpen < 0 || nextClose < nextOpen)) {
      if (--depth === 0) return text;
      at = nextClose + close.length;
    } else if (nextOpen >= 0) {
      depth++;
      at = nextOpen + open.length;
    } else return inner.trim();
  }
}

/**
 * Tags of the request that the model repeated: a pair around the whole answer or around exactly a text the
 * user sent, or one lone tag at an end. Other pairs belong to the answer.
 */
function withoutEchoedTags(text: string, sent: readonly string[], tags: readonly string[]): string {
  const all = '\n' + sent.join('\n') + '\n';
  text = text.trim();
  for (const tag of tags) {
    const open = '<' + tag + '>';
    const close = '</' + tag + '>';
    // The request escapes a closing tag of the user, and the model copies that.
    const escaped = '<\\/' + tag + '>';
    if (all.includes(close) && !all.includes(escaped)) text = text.replaceAll(escaped, close);
    if (all.includes(open) || all.includes(close)) continue;
    let from = 0;
    for (;;) {
      const start = text.indexOf(open, from);
      const end = start < 0 ? -1 : text.indexOf(close, start);
      if (end < 0) break;
      const inner = text.slice(start + open.length, end).trim();
      const rest = text.slice(end + close.length);
      if ((!text.slice(0, start).trim() && !rest.trim()) || (inner && all.includes('\n' + inner + '\n'))) {
        text = text.slice(0, start) + inner + rest;
        from = start + inner.length;
      } else from = end + close.length;
    }
    text = text.trim();
    if (text.startsWith(open) && !text.includes(close)) text = text.slice(open.length).trim() || text;
    else if (text.endsWith(close) && !text.includes(open)) text = text.slice(0, -close.length).trim();
  }
  return text;
}

function isQuoted(text: string, [open, close]: readonly [string, string]): boolean {
  return (
    text.length > 2 &&
    text.startsWith(open) &&
    text.endsWith(close) &&
    !text.slice(open.length, -close.length).includes(open)
  );
}

function withoutQuotes(text: string, source: string): string {
  if (SOURCE_QUOTES.some((pair) => isQuoted(source.trim(), pair))) return text;
  for (const pair of QUOTES) if (isQuoted(text, pair)) text = text.slice(1, -1).trim();
  return text;
}

/** How many characters stand for the start and the end of the source. */
const SOURCE_END = 12;

function sentences(text: string): string[] {
  const found: string[] = [];
  let sentence = '';
  for (let i = 0; i < text.length; i++) {
    sentence += text[i];
    const next = text[i + 1];
    if ('。！？!?\n'.includes(text[i]) || (text[i] === '.' && (next === undefined || next === ' ' || next === '\n'))) {
      found.push(sentence);
      sentence = '';
    }
  }
  if (sentence) found.push(sentence);
  return found;
}

/**
 * An answer without <output> tags, from its first to its last sentence made of the source's words. A clean-up
 * changes little, so its sentences share most pairs of characters with the source and a preamble does not.
 * The whole answer when no sentence does. An end is cut only when the rest still holds that end of the source: a
 * sentence of spoken numbers shares nothing with its digits.
 */
function cleanedSpan(text: string, source: string): string {
  const said = Array.from(fold(source));
  if (said.length < 2) return text;
  const saidText = said.join('');
  const pairs = new Set(said.slice(1).map((ch, i) => said[i] + ch));
  const parts = sentences(text);
  const folded = parts.map((part) => Array.from(fold(part)));
  let first = -1;
  let last = -1;
  for (const [i, chars] of folded.entries()) {
    const end = parts[i].trimEnd().at(-1);
    const finished = !end || SENTENCE_ENDS.includes(end);
    let own = false;
    if (chars.length >= 4) {
      const shared = chars.slice(1).filter((ch, k) => pairs.has(chars[k] + ch)).length;
      own = shared / (chars.length - 1) >= (finished ? 0.5 : 0.65);
    } else if (chars.length && finished) {
      own = saidText.includes(chars.join('')) || chars.join('').includes(saidText);
    }
    if (!own) continue;
    if (first < 0) first = i;
    last = i;
  }
  if (first < 0) return text;
  const kept = folded.slice(first, last + 1).flat();
  // Three in a row: a few English sentences have most pairs of letters.
  const runs = (chars: string[]) => chars.slice(2).map((ch, i) => chars[i] + chars[i + 1] + ch);
  const keptRuns = new Set(runs(kept));
  const holds = (end: string[]) => runs(end).filter((run) => keptRuns.has(run)).length >= (end.length - 2) / 2;
  if (!holds(said.slice(0, SOURCE_END))) first = 0;
  if (!holds(said.slice(-SOURCE_END))) last = parts.length - 1;
  while (first > 0 && folded[first - 1].length < 4) first--;
  while (last + 1 < parts.length && folded[last + 1].length < 4) last++;
  return parts
    .slice(first, last + 1)
    .join('')
    .trim();
}

/** The first valid JSON object in a text. A raw line break inside a string is allowed: small models write them. */
function firstObject(text: string): Record<string, unknown> | undefined {
  for (let start = text.indexOf('{'); start >= 0; start = text.indexOf('{', start + 1)) {
    let json = '';
    let depth = 0;
    let quoted = false;
    for (let i = start; i < text.length; i++) {
      const ch = text[i];
      if (quoted && ch === '\\') {
        json += ch + (text[++i] ?? '');
        continue;
      }
      if (ch === '"') quoted = !quoted;
      else if (!quoted && ch === '{') depth++;
      else if (!quoted && ch === '}') depth--;
      json += quoted && ch < ' ' ? JSON.stringify(ch).slice(1, -1) : ch;
      if (depth) continue;
      try {
        return JSON.parse(json) as Record<string, unknown>;
      } catch {
        break;
      }
    }
  }
  return undefined;
}

/** The content of a card that is not valid JSON: small models write the quotes of a text without a backslash. */
function brokenContent(text: string): string | undefined {
  const key = '"content"';
  const at = text.indexOf(key);
  const before = text.slice(0, Math.max(at, 0)).trimEnd();
  if (!before.endsWith('{') && !(before.endsWith(',') && before.includes('{'))) return undefined;
  const value = text.slice(at + key.length).trimStart();
  const quoted = value.slice(1).trimStart();
  const end = quoted.lastIndexOf('"');
  if (!value.startsWith(':') || !quoted.startsWith('"') || end < 1) return undefined;
  // Words after the last quote: its own closing quote is missing, and they must not get lost.
  if (Array.from(quoted.slice(end + 1)).some((ch) => !isSpace(ch) && !'}`'.includes(ch))) return undefined;
  let json = '';
  for (let i = 1; i < end; i++) {
    const ch = quoted[i];
    if (ch === '\\') json += ch + quoted[++i];
    else json += ch === '"' || ch < ' ' ? JSON.stringify(ch).slice(1, -1) : ch;
  }
  try {
    return JSON.parse('"' + json + '"') as string;
  } catch {
    return undefined;
  }
}

/** The {title, content} card asked for a new text; undefined when the model answered in plain text. */
export function readAnswer(reply: string, sent: readonly string[]): { title?: string; text: string } | undefined {
  const card = withoutThinking(reply, '');
  let answer = firstObject(card);
  if (typeof answer?.content !== 'string') answer = { content: brokenContent(card) };
  if (typeof answer.content !== 'string') return undefined;
  const text = withoutEchoedTags(answer.content, sent, REWRITE_TAGS);
  const title = typeof answer.title === 'string' ? bareTitle(withoutEchoedTags(answer.title, sent, REWRITE_TAGS)) : '';
  return title ? { title, text } : { text };
}

function bareTitle(title: string): string {
  const drop = (ch: string) => isSpace(ch) || '"“”#*'.includes(ch);
  let start = 0;
  let end = title.length;
  while (start < end && drop(title[start])) start++;
  while (end > start && drop(title[end - 1])) end--;
  return title.slice(start, end);
}
