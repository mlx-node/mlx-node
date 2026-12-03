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
  needleSpans,
  ruleSpans,
  type AgentKind,
  type FindingKind,
  type RuleNames,
  type Span,
} from './detect.js';

/** Where a finding was first seen and the groups it is in. */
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

export function maskValue(kind: FindingKind, value: string): string {
  if (kind === 'secret') return '••••••••';
  if (value.length <= 4) return '••••';
  const dots = '•'.repeat(Math.min(value.length - 4, 10));
  return `${value.slice(0, 2)}${dots}${value.slice(-2)}`;
}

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

/** The words around `target`: the value masked between U+0001 and U+0002, every other finding as its bare kind. */
function previewText(text: string, spans: readonly Span[], target: Span): string {
  const from = Math.max(0, target.start - PREVIEW_SIDE);
  const to = Math.min(text.length, target.end + PREVIEW_SIDE);
  const others = disjoint(spans.filter((s) => s !== target && (s.end <= target.start || s.start >= target.end)));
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
  const secretSpans: Span[] = replaced.map((rep) => {
    const start = newPosition(rep.start, replaced);
    return {
      start,
      end: start + rep.put.length,
      kind: 'secret',
      value: firstPass.find((p) => p.span.start === rep.start)!.span.value,
    };
  });
  const spans = [...ruleSpans(text, ctx.names, { shapes }), ...extraSpans(text, ctx.extras)];
  if (field && shapes && text.length >= 4 && !isPlaceholderOnly(text)) {
    spans.push({ start: 0, end: text.length, kind: 'secret_field', value: text });
  }
  const chosen: { span: Span; put: string }[] = [];
  const all = [...secretSpans, ...spans];
  for (const span of spans) {
    const added = ctx.table.add(span.kind, span.value, place);
    if (added.fresh) added.finding.preview = previewText(text, all, span);
    if (ctx.redacted !== null && ctx.redacted(added.finding)) chosen.push({ span, put: added.finding.placeholder });
  }
  for (const finding of fresh) {
    const span = secretSpans.find((s) => s.value === finding.value);
    finding.preview =
      span === undefined ? `\u0001${maskValue('secret', finding.value)}\u0002` : previewText(text, all, span);
  }
  if (ctx.redacted === null || chosen.length === 0) return cleanPieces;
  const merged = merge(chosen);
  for (const rep of merged) ctx.counts.set(rep.kind, (ctx.counts.get(rep.kind) ?? 0) + 1);
  return applyPieces(cleanPieces, merged);
}

function isPlaceholderOnly(text: string): boolean {
  return text.startsWith('[') && text.endsWith(']') && text.indexOf(']') === text.length - 1;
}
