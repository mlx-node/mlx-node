import type { ComposerEdit } from '../../../components/arc-x/composer/composer';

/** A longer piece counts as pasted; a shorter one is a name, an address or a line the user means. */
export const PASTED_MIN = 80;

/** `[start, end)` in the text, sorted, never touching. */
type Span = readonly [start: number, end: number];

export interface PasteMark {
  text: string;
  spans: readonly Span[];
  /** Earlier texts of this box and their pasted parts: Undo goes back to one of them. */
  past: ReadonlyMap<string, readonly Span[]>;
}

export const NO_PASTE: PasteMark = { text: '', spans: [], past: new Map() };

/** Undo steps to know by heart. A text that is not among them is compared like any other change. */
const PAST_MAX = 60;

/** Writes that come from the keyboard, however long: a composition replaces its whole text again and again. */
const TYPED = new Set(['insertText', 'insertCompositionText', 'insertFromComposition', 'insertReplacementText']);

function joined(spans: readonly Span[]): Span[] {
  const out: Span[] = [];
  for (const [start, end] of [...spans].sort((a, b) => a[0] - b[0])) {
    if (start >= end) continue;
    const last = out.at(-1);
    if (last !== undefined && start <= last[1]) out[out.length - 1] = [last[0], Math.max(last[1], end)];
    else out.push([start, end]);
  }
  return out;
}

/** The piece that changed: `[start, wasEnd)` of the old text became `[start, end)` of the new one. */
function changed(was: string, now: string, edit: ComposerEdit): { start: number; wasEnd: number; end: number } {
  // Everything behind the caret stood there before, which tells a repeated letter from the one next to it.
  const behind = now.length - edit.caret;
  let end = edit.caret;
  let wasEnd = was.length - behind;
  if (wasEnd < 0 || was.slice(wasEnd) !== now.slice(end)) {
    let same = 0;
    const most = Math.min(was.length, now.length);
    while (same < most && was[was.length - 1 - same] === now[now.length - 1 - same]) same += 1;
    end = now.length - same;
    wasEnd = was.length - same;
  }
  let start = 0;
  const most = Math.min(edit.from ?? end, end, wasEnd);
  while (start < most && was[start] === now[start]) start += 1;
  // The texts can share letters on both sides of a deletion.
  return { start, wasEnd: Math.max(wasEnd, start), end: Math.max(end, start) };
}

/** The mark after one change of the box by the user. */
export function markEdit(mark: PasteMark, text: string, edit: ComposerEdit): PasteMark {
  const past = new Map(mark.past);
  past.delete(mark.text);
  past.set(mark.text, mark.spans);
  for (const old of past.keys()) {
    if (past.size <= PAST_MAX) break;
    past.delete(old);
  }
  const known = edit.kind === 'historyUndo' || edit.kind === 'historyRedo' ? past.get(text) : undefined;
  if (known !== undefined) return { text, spans: known, past };

  const { start, wasEnd, end } = changed(mark.text, text, edit);
  const shift = end - wasEnd;
  const spans: Span[] = [];
  for (const [from, to] of mark.spans) {
    if (to <= start) spans.push([from, to]);
    else if (from >= wasEnd) spans.push([from + shift, to + shift]);
    // A word put right inside a pasted part does not make the rest of it typed.
    else if (from <= start && to >= wasEnd) spans.push([from, to + shift]);
    else {
      if (from < start) spans.push([from, start]);
      if (to > wasEnd) spans.push([end, to + shift]);
    }
  }
  if (end - start > PASTED_MIN && !TYPED.has(edit.kind)) spans.push([start, end]);
  return { text, spans: joined(spans), past };
}

/** The pasted parts of the text as it is sent, each exactly as it stands there. `sent` is a slice of the marked text. */
export function pastedParts(mark: PasteMark, sent: string): string[] {
  const from = mark.text.indexOf(sent);
  if (from === -1) return sent.length > PASTED_MIN ? [sent] : [];
  const parts = mark.spans
    .map(([start, end]) => sent.slice(Math.max(0, start - from), Math.max(0, end - from)))
    .filter((part) => part.length > PASTED_MIN);
  return [...new Set(parts)];
}

/** The mark of a text that comes back after a failed send. */
export function markAgain(text: string, parts: readonly string[]): PasteMark {
  const spans: Span[] = [];
  for (const part of parts) {
    for (let at = text.indexOf(part); at !== -1 && part !== ''; at = text.indexOf(part, at + part.length)) {
      spans.push([at, at + part.length]);
    }
  }
  return { text, spans: joined(spans), past: new Map() };
}
