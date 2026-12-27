/** Which part of the draft the panel works on, and where its text goes when the draft changed meanwhile. */

import { attachedTo, boundarySpace, hasLetterOrDigit } from '../../lib/boundary-space';
import { isWhitespace } from '../../lib/text-scan';

/** The draft and the selection in it; `start` is `end` when nothing is selected. */
export interface DraftView {
  /** The conversation of the draft. */
  thread: string;
  value: string;
  start: number;
  end: number;
}

export type Scope = 'insert' | 'selection' | 'draft';

export interface Placement {
  scope: Scope;
  start: number;
  end: number;
  /** The words with the spaces they need beside the draft. */
  text: string;
  /** The words to replace are gone, so the text goes in at the caret. */
  moved: boolean;
}

/** The boxes where the user put the caret. A box nobody touched has its caret at 0, also with a draft in it. */
const touched = new WeakSet<HTMLTextAreaElement>();

/** Notes the first touch of `area`. Returns the clean-up. */
export function watchCaret(area: HTMLTextAreaElement): () => void {
  const mark = (event: Event): void => {
    // Tab only walks through the box to the microphone.
    if (event instanceof KeyboardEvent && (event.key === 'Tab' || event.key === 'Shift')) return;
    touched.add(area);
  };
  area.addEventListener('pointerdown', mark);
  area.addEventListener('keydown', mark);
  return () => {
    area.removeEventListener('pointerdown', mark);
    area.removeEventListener('keydown', mark);
  };
}

/** The draft with its selection, less the white space around the selected words: a triple click takes the line break. */
export function viewDraft(area: HTMLTextAreaElement, thread: string, value: string): DraftView {
  let start = Math.min(area.selectionStart, value.length);
  let end = Math.min(area.selectionEnd, value.length);
  if (end === 0 && !touched.has(area)) return { thread, value, start: value.length, end: value.length };
  if (start === end) return { thread, value, start, end };
  while (end > start && isWhitespace(value.charAt(end - 1))) end -= 1;
  while (start < end && isWhitespace(value.charAt(start))) start += 1;
  return { thread, value, start, end };
}

/** The words that a request works on, followed through the edits of their draft. */
export interface Origin extends DraftView {
  /** The draft is not as it was. */
  edited: boolean;
  /** The words are not as they were. */
  lost: boolean;
  /** What stood against the words, such as the rest of a word that was selected in part. */
  before: string;
  after: string;
}

export function originOf(view: DraftView): Origin {
  const { value, start, end } = view;
  return {
    ...view,
    edited: false,
    lost: false,
    before: attachedTo(value, start, 'before'),
    after: attachedTo(value, end, 'after'),
  };
}

function sharedStart(a: string, b: string, max: number): number {
  let at = 0;
  while (at < max && a.charAt(at) === b.charAt(at)) at += 1;
  return at;
}

/** `origin` after the edit that made `now`. The caret stands after what was typed, so equal words are no trouble. */
export function follow(origin: Origin, now: DraftView): Origin {
  const { value } = origin;
  if (now.thread !== origin.thread || now.value === value) return origin;
  let kept = now.value.length - now.end;
  if (now.start !== now.end || !value.endsWith(now.value.slice(now.end))) {
    // Not typed there: the longest end that both have.
    kept = 0;
    const most = Math.min(value.length, now.value.length);
    while (kept < most && value.at(-1 - kept) === now.value.at(-1 - kept)) kept += 1;
  }
  const editEnd = value.length - kept;
  const editStart = sharedStart(value, now.value, Math.min(editEnd, now.value.length - kept));
  const next = { ...origin, value: now.value, edited: true };
  if (origin.lost || origin.end <= editStart) return next;
  if (origin.start < editEnd) return { ...next, lost: true };
  const moved = now.value.length - value.length;
  return { ...next, start: origin.start + moved, end: origin.end + moved };
}

/** What `scope` replaces in `now`, or null when that changed. */
function findRange(scope: Scope, origin: Origin, now: DraftView): { start: number; end: number } | null {
  if (now.thread !== origin.thread) return null;
  if (scope === 'draft') return origin.edited ? null : { start: 0, end: now.value.length };
  const { start, end } = origin;
  if (origin.lost || start === end) return null;
  // "May 1" is not in "May 10", nor "10" in "10,000", though the letters are.
  const before = attachedTo(now.value, start, 'before');
  const after = attachedTo(now.value, end, 'after');
  if (before !== origin.before && hasLetterOrDigit(before)) return null;
  return after !== origin.after && hasLetterOrDigit(after) ? null : { start, end };
}

/** Where `text` goes: over the words it was made from, else at the caret of `now`. */
export function place(text: string, scope: Scope, origin: Origin, now: DraftView): Placement {
  const range = scope === 'insert' ? null : findRange(scope, follow(origin, now), now);
  if (range !== null) return { scope, ...range, text, moved: false };
  const at = now.end;
  const before = boundarySpace(now.value.slice(0, at), text);
  const after = boundarySpace(text, now.value.slice(at));
  return { scope: 'insert', start: at, end: at, text: before + text + after, moved: scope !== 'insert' };
}
