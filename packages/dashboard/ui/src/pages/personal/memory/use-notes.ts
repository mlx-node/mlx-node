/** The notes of the page: a list for each kind, so each one has its own number of notes and its own "Show more". */

import { useMemo, useRef } from 'react';

import { noteList } from '../../../lib/personal/lists';
import { type Live, type Paged, useResource } from '../../../lib/personal/resource';
import type { NoteKind, PersonalNote } from '../../../lib/personal/types';
import { NOTE_KINDS } from '../../../lib/personal/types';

export type NoteLists = Readonly<Record<NoteKind, Paged<PersonalNote>>>;

export interface FoundNotes {
  /** What the lists were searched for. */
  query: string;
  lists: NoteLists;
}

export interface LiveNotes extends Live<FoundNotes> {
  more: (kind: NoteKind) => void;
  loadingMore: readonly NoteKind[];
}

/** The rows of the last search stay until every kind has answered the new one. */
export function useMemoryNotes(query: string): LiveNotes {
  const all: Record<NoteKind, Live<Paged<PersonalNote>>> = {
    rule: useResource(noteList.of({ kind: 'rule', query })),
    preference: useResource(noteList.of({ kind: 'preference', query })),
    person: useResource(noteList.of({ kind: 'person', query })),
    fact: useResource(noteList.of({ kind: 'fact', query })),
    plan: useResource(noteList.of({ kind: 'plan', query })),
  };
  const lives = NOTE_KINDS.map((kind) => all[kind]);
  const [rule, preference, person, fact, plan] = lives.map((live) => live.data);
  const now = useMemo<FoundNotes | null>(
    () =>
      rule && preference && person && fact && plan ? { query, lists: { rule, preference, person, fact, plan } } : null,
    [query, rule, preference, person, fact, plan],
  );
  const last = useRef<FoundNotes | null>(null);
  const error = lives.find((live) => live.error !== null)?.error ?? null;
  if (now !== null || error !== null) last.current = now;
  const data = now ?? last.current;
  return {
    data,
    error,
    isLoading: data === null && error === null,
    isRefreshing: lives.some((live) => live.isRefreshing) || (now === null && data !== null),
    isLoadingMore: lives.some((live) => live.isLoadingMore),
    reload: () => {
      for (const live of lives) live.reload();
    },
    loadMore: () => {
      for (const live of lives) live.loadMore();
    },
    more: (kind) => all[kind].loadMore(),
    loadingMore: NOTE_KINDS.filter((kind) => all[kind].isLoadingMore),
  };
}
