/** Which part of the draft the panel works on, and where its text goes when the draft changed meanwhile. */

import { boundarySpace, isInsideWord } from '../../lib/boundary-space';
import { isWhitespace } from '../../lib/text-scan';

/** The draft and the selection in it; `start` is `end` when nothing is selected. */
export interface DraftView {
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
export function viewDraft(area: HTMLTextAreaElement, value: string): DraftView {
  let start = Math.min(area.selectionStart, value.length);
  let end = Math.min(area.selectionEnd, value.length);
  if (end === 0 && !touched.has(area)) return { value, start: value.length, end: value.length };
  if (start === end) return { value, start, end };
  while (end > start && isWhitespace(value.charAt(end - 1))) end -= 1;
  while (start < end && isWhitespace(value.charAt(start))) start += 1;
  return { value, start, end };
}

/** Where the words of `view` that `scope` replaces are in `value` now, or null when they changed or are in doubt. */
function findRange(scope: Scope, view: DraftView, value: string): { start: number; end: number } | null {
  if (scope === 'draft') return value === view.value ? { start: 0, end: value.length } : null;
  const source = view.value.slice(view.start, view.end);
  if (source === '') return null;
  const rest = view.value.slice(view.start);
  // The text before and in the selection is the same, or the text in and after it.
  const starts: number[] = [];
  if (value.startsWith(view.value.slice(0, view.end))) starts.push(view.start);
  if (value.endsWith(rest)) starts.push(value.length - rest.length);
  const [start] = starts;
  if (start === undefined || starts.some((other) => other !== start)) return null;
  const end = start + source.length;
  // "May 1" is not in "May 10", though its letters are.
  const grew = (at: number, before: number): boolean => isInsideWord(value, at) && !isInsideWord(view.value, before);
  return grew(start, view.start) || grew(end, view.end) ? null : { start, end };
}

/** Where `text` goes: over the words it was made from, else at the caret of `now`. */
export function place(text: string, scope: Scope, made: DraftView, now: DraftView): Placement {
  const range = scope === 'insert' ? null : findRange(scope, made, now.value);
  if (range !== null) return { scope, ...range, text, moved: false };
  const at = now.end;
  const before = boundarySpace(now.value.slice(0, at), text);
  const after = boundarySpace(text, now.value.slice(at));
  return { scope: 'insert', start: at, end: at, text: before + text + after, moved: scope !== 'insert' };
}
