/**
 * The findings of one export and how a text is redacted with them. A text may come in pieces (the streamed chunks of
 * one message, one line each): it is searched whole, and a replacement that crosses pieces lands in the first one.
 *
 * The app's own secrets go first and always. Then every rule and agent span whose finding is redacted becomes its
 * placeholder: the same value is the same `[<kind>_<n>]` in every file of the export. The home folder becomes `~`, the
 * user name `<user>`, the host name `<host>`.
 */

import {
  disjoint,
  extraSpans,
  isCredentialSpan,
  needleSpans,
  ruleSpans,
  type AgentKind,
  type FindingKind,
  type RuleNames,
  type Span,
} from './detect.js';
import { maskValue } from './mask.js';
import { FINDINGS_SHOWN_MAX } from './types.js';

/** Where a finding was first seen; `group`: the contents of its file joined by `+`, all needed for the file. */
export interface FindingPlace {
  where: string;
  group: string;
}

export interface Finding {
  id: string;
  kind: FindingKind;
  value: string;
  placeholder: string;
  count: number;
  where: string;
  groups: Set<string>;
  /** The first place's text around it, other findings already in their placeholders, this one masked. */
  preview: string;
}

/** Characters of context on each side of a preview. */
const PREVIEW_SIDE = 36;

function placeholderOf(kind: FindingKind, n: number): string {
  if (kind === 'home') return '~';
  if (kind === 'user') return '<user>';
  if (kind === 'host') return '<host>';
  return `[${kind}_${n}]`;
}

/** The findings of one export, in the order they are first seen; the numbers of a kind count from 1. */
export class FindingTable {
  readonly byKey = new Map<string, Finding>();
  private readonly counts = new Map<FindingKind, number>();

  get(kind: FindingKind, value: string): Finding | undefined {
    return this.byKey.get(`${kind}\u0000${value}`);
  }

  /** The finding of `kind` and `value`, counted once more; a new one has an empty preview for the caller to fill. */
  add(kind: FindingKind, value: string, place: FindingPlace): { finding: Finding; fresh: boolean } {
    const known = this.get(kind, value);
    if (known !== undefined) {
      known.count++;
      known.groups.add(place.group);
      return { finding: known, fresh: false };
    }
    const n = (this.counts.get(kind) ?? 0) + 1;
    this.counts.set(kind, n);
    const finding: Finding = {
      id: `f${this.byKey.size + 1}`,
      kind,
      value,
      placeholder: placeholderOf(kind, n),
      count: 1,
      where: place.where,
      groups: new Set([place.group]),
      preview: '',
    };
    this.byKey.set(`${kind}\u0000${value}`, finding);
    return { finding, fresh: true };
  }

  list(): Finding[] {
    return [...this.byKey.values()];
  }
}

/** What one text is searched with. */
export interface RedactContext {
  needles: readonly string[];
  names: RuleNames;
  extras: readonly { text: string; kind: AgentKind }[];
  table: FindingTable;
  /** Null while scanning: every finding is recorded and nothing is written. */
  redacted: ((finding: Finding) => boolean) | null;
  /** Replacements made, per kind. */
  counts: Map<FindingKind, number>;
  /** The session's own ids (its id, its subagents', its tool calls'): never a token or a secret field. */
  known: ReadonlySet<string>;
}

interface Replacement {
  start: number;
  end: number;
  put: string;
  kind: FindingKind;
}

/** The pieces with each replacement in place: it lands in the piece it starts in; the rest of it is cut from the next. */
function applyPieces(pieces: readonly string[], replacements: readonly Replacement[]): string[] {
  if (replacements.length === 0) return [...pieces];
  const whole = pieces.join('');
  let text = '';
  let at = 0;
  for (const rep of replacements) {
    text += whole.slice(at, rep.start) + rep.put;
    at = rep.end;
  }
  text += whole.slice(at);
  const out: string[] = [];
  let from = 0;
  let offset = 0;
  for (let i = 0; i < pieces.length; i++) {
    offset += pieces[i]!.length;
    const to = i === pieces.length - 1 ? text.length : newPosition(offset, replacements);
    out.push(text.slice(from, Math.max(from, to)));
    from = Math.max(from, to);
  }
  return out;
}

/** Where `at` of the original text is in the replaced one; inside a replacement, the end of its placeholder. */
function newPosition(at: number, replacements: readonly Replacement[]): number {
  let delta = 0;
  for (const rep of replacements) {
    if (rep.end <= at) {
      delta += rep.put.length - (rep.end - rep.start);
      continue;
    }
    if (rep.start < at) return rep.start + delta + rep.put.length;
    break;
  }
  return at + delta;
}

/** Overlapping spans merged into one replacement each: the earliest (then longest) gives the placeholder. */
function merge(spans: readonly { span: Span; put: string }[]): Replacement[] {
  const sorted = [...spans].sort((a, b) => a.span.start - b.span.start || b.span.end - a.span.end);
  const out: Replacement[] = [];
  for (const { span, put } of sorted) {
    const last = out.at(-1);
    if (last !== undefined && span.start < last.end) {
      last.end = Math.max(last.end, span.end);
      continue;
    }
    out.push({ start: span.start, end: span.end, put, kind: span.kind });
  }
  return out;
}

/** The spans of one text sorted by start once, with the longest: a preview finds its neighbours by binary search. */
interface SpanIndex {
  sorted: Span[];
  longest: number;
}

function indexOf(spans: readonly Span[]): SpanIndex {
  let longest = 0;
  for (const span of spans) longest = Math.max(longest, span.end - span.start);
  return { sorted: [...spans].sort((a, b) => a.start - b.start), longest };
}

/** The spans that can reach into `[from, to)`: every one that starts at or after `from - longest` and before `to`. */
function near(index: SpanIndex, from: number, to: number): Span[] {
  const first = from - index.longest;
  let lo = 0;
  let hi = index.sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (index.sorted[mid]!.start < first) lo = mid + 1;
    else hi = mid;
  }
  const out: Span[] = [];
  for (let i = lo; i < index.sorted.length && index.sorted[i]!.start < to; i++) out.push(index.sorted[i]!);
  return out;
}

/** The words around `target`: the value masked between U+0001 and U+0002, every other finding as its bare kind. */
function previewText(text: string, index: SpanIndex, target: Span): string {
  const from = Math.max(0, target.start - PREVIEW_SIDE);
  const to = Math.min(text.length, target.end + PREVIEW_SIDE);
  const others = disjoint(
    near(index, from, to).filter((s) => s !== target && (s.end <= target.start || s.start >= target.end)),
  );
  const shown = [...others, target].sort((a, b) => a.start - b.start);
  let out = '';
  let at = from;
  for (const span of shown) {
    if (span.end <= from || span.start >= to) continue;
    if (span.start > at) out += text.slice(at, span.start);
    out += span === target ? `\u0001${maskValue(span.kind, span.value)}\u0002` : bareKind(span.kind);
    at = Math.max(at, span.end);
  }
  if (at < to) out += text.slice(at, to);
  let flat = '';
  for (const ch of out) {
    const code = ch.charCodeAt(0);
    flat += code < 32 && code !== 1 && code !== 2 ? ' ' : ch;
  }
  return `${from > 0 ? '…' : ''}${flat}${to < text.length ? '…' : ''}`;
}

function bareKind(kind: FindingKind): string {
  return kind === 'home' || kind === 'user' || kind === 'host' ? placeholderOf(kind, 0) : `[${kind}]`;
}

/**
 * One text, in its pieces: the app's secrets out first, then every finding recorded (scan) or replaced when
 * redacted (save). `shapes`: token shapes and secret-named fields count here. `field`: the whole text is the value
 * of a field named like a secret.
 */
export function redactPieces(
  pieces: readonly string[],
  ctx: RedactContext,
  place: FindingPlace,
  shapes: boolean,
  field: boolean,
): string[] {
  const whole = pieces.join('');
  if (whole.length === 0) return [...pieces];
  const fresh: Finding[] = [];
  const firstPass: { span: Span; put: string }[] = [];
  for (const span of needleSpans(whole, ctx.needles)) {
    const added = ctx.table.add('secret', span.value, place);
    if (added.fresh) fresh.push(added.finding);
    firstPass.push({ span, put: added.finding.placeholder });
  }
  const replaced = merge(firstPass);
  if (replaced.length > 0) ctx.counts.set('secret', (ctx.counts.get('secret') ?? 0) + replaced.length);
  const cleanPieces = applyPieces(pieces, replaced);
  const text = cleanPieces.join('');
  // The secrets where their placeholders now stand, so a preview shows them by kind.
  const valueAt = new Map<number, string>();
  for (const p of firstPass) if (!valueAt.has(p.span.start)) valueAt.set(p.span.start, p.span.value);
  let delta = 0;
  const secretSpans: Span[] = replaced.map((rep) => {
    const start = rep.start + delta;
    delta += rep.put.length - (rep.end - rep.start);
    return { start, end: start + rep.put.length, kind: 'secret', value: valueAt.get(rep.start)! };
  });
  const spans = [
    ...ruleSpans(text, ctx.names, { shapes }).filter(
      (span) => !(span.kind === 'token' && !isCredentialSpan(span) && ctx.known.has(span.value)),
    ),
    ...extraSpans(text, ctx.extras),
  ];
  if (field && shapes && text.length >= 4 && !isPlaceholderOnly(text)) {
    spans.push({ start: 0, end: text.length, kind: 'secret_field', value: text });
  }
  const chosen: { span: Span; put: string }[] = [];
  let index: SpanIndex | null = null;
  // Only the findings the sheet lists get a preview.
  const preview = (span: Span): string => {
    index ??= indexOf([...secretSpans, ...spans]);
    return previewText(text, index, span);
  };
  for (const span of spans) {
    const added = ctx.table.add(span.kind, span.value, place);
    if (added.fresh && ctx.table.byKey.size <= FINDINGS_SHOWN_MAX) added.finding.preview = preview(span);
    if (ctx.redacted !== null && ctx.redacted(added.finding)) chosen.push({ span, put: added.finding.placeholder });
  }
  const firstSpan = new Map<string, Span>();
  for (const span of secretSpans) if (!firstSpan.has(span.value)) firstSpan.set(span.value, span);
  for (const finding of fresh) {
    const span = firstSpan.get(finding.value);
    finding.preview = span === undefined ? `\u0001${maskValue('secret', finding.value)}\u0002` : preview(span);
  }
  if (ctx.redacted === null || chosen.length === 0) return cleanPieces;
  const merged = merge(chosen);
  for (const rep of merged) ctx.counts.set(rep.kind, (ctx.counts.get(rep.kind) ?? 0) + 1);
  return applyPieces(cleanPieces, merged);
}

function isPlaceholderOnly(text: string): boolean {
  return text.startsWith('[') && text.endsWith(']') && text.indexOf(']') === text.length - 1;
}

function recordSpans(
  whole: string,
  secondarySpans: (text: string) => Span[],
  ctx: RedactContext,
  place: FindingPlace,
): void {
  if (whole.length === 0) return;
  const fresh: Finding[] = [];
  const firstPass: { span: Span; put: string }[] = [];
  for (const span of needleSpans(whole, ctx.needles)) {
    const added = ctx.table.add('secret', span.value, place);
    if (added.fresh) fresh.push(added.finding);
    firstPass.push({ span, put: added.finding.placeholder });
  }
  const replaced = merge(firstPass);
  if (replaced.length > 0) ctx.counts.set('secret', (ctx.counts.get('secret') ?? 0) + replaced.length);
  const text = applyPieces([whole], replaced)[0]!;
  const valueAt = new Map<number, string>();
  for (const p of firstPass) if (!valueAt.has(p.span.start)) valueAt.set(p.span.start, p.span.value);
  let delta = 0;
  const secretSpans: Span[] = replaced.map((rep) => {
    const start = rep.start + delta;
    delta += rep.put.length - (rep.end - rep.start);
    return { start, end: start + rep.put.length, kind: 'secret', value: valueAt.get(rep.start)! };
  });
  const spans = secondarySpans(text);
  const chosen: { span: Span; put: string }[] = [];
  let index: SpanIndex | null = null;
  const preview = (span: Span): string => {
    index ??= indexOf([...secretSpans, ...spans]);
    return previewText(text, index, span);
  };
  for (const span of spans) {
    const added = ctx.table.add(span.kind, span.value, place);
    if (added.fresh && ctx.table.byKey.size <= FINDINGS_SHOWN_MAX) added.finding.preview = preview(span);
    if (ctx.redacted !== null && ctx.redacted(added.finding)) chosen.push({ span, put: added.finding.placeholder });
  }
  const firstSpan = new Map<string, Span>();
  for (const span of secretSpans) if (!firstSpan.has(span.value)) firstSpan.set(span.value, span);
  for (const finding of fresh) {
    const span = firstSpan.get(finding.value);
    finding.preview = span === undefined ? `\u0001${maskValue('secret', finding.value)}\u0002` : preview(span);
  }
  if (ctx.redacted === null || chosen.length === 0) return;
  for (const rep of merge(chosen)) ctx.counts.set(rep.kind, (ctx.counts.get(rep.kind) ?? 0) + 1);
}

function isNonAsciiLatin1(text: string): boolean {
  let nonAscii = false;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code > 0xff) return false;
    if (code >= 0x80) nonAscii = true;
  }
  return nonAscii;
}

function bufferHasUtf16(bytes: Buffer, text: string): boolean {
  if (text.length === 0) return false;
  const le = Buffer.from(text, 'utf16le');
  if (bytes.includes(le)) return true;
  const be = Buffer.from(le);
  be.swap16();
  return bytes.includes(be);
}

function bufferHasEncodedLiteral(bytes: Buffer, text: string): boolean {
  if (text.length === 0) return false;
  if (isNonAsciiLatin1(text) && bytes.includes(Buffer.from(text, 'latin1'))) return true;
  return bufferHasUtf16(bytes, text);
}

/**
 * True when a validated `BROWSER_SHOT` image data-URL line or its decoded raster bytes (UTF-8, Latin-1, or
 * UTF-16LE/BE metadata) match a secret needle, selected redaction text, or credential span.
 */
export function hasSecretInPicture(rawLine: string, decoded: Buffer, ctx: RedactContext): boolean {
  if (needleSpans(rawLine, ctx.needles).length > 0) return true;
  if (extraSpans(rawLine, ctx.extras).length > 0) return true;
  const utf8 = decoded.toString('utf8');
  if (needleSpans(utf8, ctx.needles).length > 0) return true;
  if (extraSpans(utf8, ctx.extras).length > 0) return true;
  if (ruleSpans(utf8, ctx.names, { shapes: true }).some((span) => isCredentialSpan(span))) return true;
  for (const needle of ctx.needles) if (bufferHasEncodedLiteral(decoded, needle)) return true;
  for (const extra of ctx.extras) if (bufferHasEncodedLiteral(decoded, extra.text)) return true;
  return false;
}

/**
 * Records findings from a valid `BROWSER_SHOT` image data-URL withheld from export because its raw or decoded bytes
 * matched a secret, extra, or decoded credential, without recording non-credential base64 or binary token false
 * positives.
 */
export function recordPictureFindings(rawLine: string, decoded: Buffer, ctx: RedactContext, place: FindingPlace): void {
  recordSpans(rawLine, (text) => extraSpans(text, ctx.extras), ctx, place);
  const utf8 = decoded.toString('utf8');
  recordSpans(
    utf8,
    (text) => [
      ...ruleSpans(text, ctx.names, { shapes: true }).filter((span) => isCredentialSpan(span)),
      ...extraSpans(text, ctx.extras),
    ],
    ctx,
    place,
  );
  for (const needle of ctx.needles) {
    if (needle.length === 0 || rawLine.includes(needle) || utf8.includes(needle)) continue;
    if (!bufferHasEncodedLiteral(decoded, needle)) continue;
    const added = ctx.table.add('secret', needle, place);
    if (added.fresh && ctx.table.byKey.size <= FINDINGS_SHOWN_MAX) {
      added.finding.preview = `\u0001${maskValue('secret', needle)}\u0002`;
    }
    ctx.counts.set('secret', (ctx.counts.get('secret') ?? 0) + 1);
  }
  for (const extra of ctx.extras) {
    if (extra.text.length === 0 || rawLine.includes(extra.text) || utf8.includes(extra.text)) continue;
    if (!bufferHasEncodedLiteral(decoded, extra.text)) continue;
    const added = ctx.table.add(extra.kind, extra.text, place);
    if (added.fresh && ctx.table.byKey.size <= FINDINGS_SHOWN_MAX) {
      added.finding.preview = `\u0001${maskValue(extra.kind, extra.text)}\u0002`;
    }
    if (ctx.redacted !== null && ctx.redacted(added.finding)) {
      ctx.counts.set(extra.kind, (ctx.counts.get(extra.kind) ?? 0) + 1);
    }
  }
}
