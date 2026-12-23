/** The words of the message box, which of them were pasted, and what the message answers. All of it outlives the page. */

import { useSyncExternalStore } from 'react';

import type { ComposerEdit } from '../../../components/arc-x/composer/composer';
import { onForget } from '../../../lib/personal/resource';
import type { PersonalMessage } from '../../../lib/personal/types';
import { getDraftHostScope, readDraft, subscribeDraftText, writeDraft } from '../../chat/drafts';
import { markAgain, markEdit, NO_PASTE, PASTED_MIN, type PasteMark, pastedParts } from './pasted';
import { PLACE } from './place';

/** By host, as the drafts are. */
const marks = new Map<string, PasteMark>();
const subjects = new Map<string, PersonalMessage>();
const listeners = new Set<() => void>();

export function useDraftText(): string {
  return useSyncExternalStore(subscribeDraftText, () => readDraft(PLACE));
}

/** Only typed words can allow something, so a long text of unknown origin counts as pasted. */
export const unknownParts = (text: string): string[] => (text.length > PASTED_MIN ? [text] : []);

/** The mark of the text that is in the box, also when something else than this file wrote it. */
function markOf(text: string): PasteMark {
  const mark = marks.get(getDraftHostScope()) ?? NO_PASTE;
  return mark.text === text ? mark : markAgain(text, unknownParts(text));
}

/** A change of the box by hand. */
export function editDraft(text: string, edit: ComposerEdit): void {
  marks.set(getDraftHostScope(), markEdit(markOf(readDraft(PLACE)), text, edit));
  writeDraft(PLACE, text);
}

/** Text that comes back to the box. `pasted`: its pasted parts; without them a long text counts as one. */
export function putDraft(text: string, pasted: readonly string[] = unknownParts(text)): void {
  marks.set(getDraftHostScope(), markAgain(text, pasted));
  writeDraft(PLACE, text);
}

/** The pasted parts of the text in the box. */
export function draftPasted(): string[] {
  const text = readDraft(PLACE);
  return pastedParts(markOf(text), text);
}

/** The message of Personal that the text in the box answers. */
export function useSubject(): PersonalMessage | null {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => subjects.get(getDraftHostScope()) ?? null,
  );
}

export function setSubject(message: PersonalMessage | null): void {
  const scope = getDraftHostScope();
  if (message === null) subjects.delete(scope);
  else subjects.set(scope, message);
  for (const listener of listeners) listener();
}

// The words in the box are the user's and stay; the message they answer is deleted.
onForget(() => {
  subjects.clear();
  for (const listener of listeners) listener();
});
