/** Words on the Memory page that are not saved yet: the add field and the open editor. They outlive a look at another tab. */

import { useSyncExternalStore } from 'react';

import type { NoteDraft } from '../../../components/arc-x/memory-notes/memory-add';
import type { MemoryDraft } from '../../../components/arc-x/memory-notes/memory-groups';
import { onForget } from '../../../lib/personal/resource';
import type { NoteKind } from '../../../lib/personal/types';
import { getDraftHostScope, subscribeHostScope } from '../../chat/drafts';

/** By host, as the drafts of the conversation are. */
const added = new Map<string, NoteDraft<NoteKind>>();
const edited = new Map<string, MemoryDraft<NoteKind>>();

onForget(() => {
  added.clear();
  edited.clear();
});

/** Puts words into the add field, after those that wait there. */
export function draftNote(text: string): void {
  const host = getDraftHostScope();
  const was = added.get(host);
  added.set(host, { text: was === undefined ? text : `${was.text} ${text}`, kind: was?.kind ?? 'fact' });
}

export interface NoteDrafts {
  /** The host these are for: with another one the fields start again. */
  host: string;
  add: NoteDraft<NoteKind> | null;
  edit: MemoryDraft<NoteKind> | null;
  keepAdd: (draft: NoteDraft<NoteKind>) => void;
  keepEdit: (draft: MemoryDraft<NoteKind> | null) => void;
}

/** A field reads its words once, when it opens. */
export function useNoteDrafts(): NoteDrafts {
  const host = useSyncExternalStore(subscribeHostScope, getDraftHostScope);
  return {
    host,
    add: added.get(host) ?? null,
    edit: edited.get(host) ?? null,
    keepAdd: (draft) => {
      if (draft.text === '') added.delete(host);
      else added.set(host, draft);
    },
    keepEdit: (draft) => {
      if (draft === null) edited.delete(host);
      else edited.set(host, draft);
    },
  };
}
