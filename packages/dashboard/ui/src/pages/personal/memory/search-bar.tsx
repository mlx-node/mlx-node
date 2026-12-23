import { type ReactElement, type Ref, useEffect, useEffectEvent, useState } from 'react';

import { MemoryToolbar } from '../../../components/arc-x/memory-notes/memory-toolbar';
import { MEMORY_KINDS } from '../../../components/arc-x/memory-notes/memory-words';
import type { NoteKind } from '../../../lib/personal/types';

export const SEARCH_MS = 220;

export interface SearchBarProps {
  view: NoteKind | 'all';
  onViewChange: (view: NoteKind | 'all') => void;
  /** What the host was asked for. */
  query: string;
  onQueryChange: (query: string) => void;
  searchRef: Ref<Pick<HTMLElement, 'focus'>>;
}

/** The kinds and the search. The host is asked when the typing rests. */
export function SearchBar({ view, onViewChange, query, onQueryChange, searchRef }: SearchBarProps): ReactElement {
  const [typed, setTyped] = useState(query);
  /** The query as it came, and the last one that came from the field. */
  const [seen, setSeen] = useState({ query, own: query });
  if (seen.query !== query) {
    setSeen({ query, own: query });
    if (seen.own !== query) setTyped(query);
  }
  const send = useEffectEvent((next: string) => {
    if (next === query) return;
    setSeen((current) => ({ ...current, own: next }));
    onQueryChange(next);
  });
  useEffect(() => {
    const next = typed.trim();
    // An empty field shows the notes again at once.
    const timer = window.setTimeout(() => send(next), next === '' ? 0 : SEARCH_MS);
    return () => window.clearTimeout(timer);
  }, [typed]);
  return (
    <MemoryToolbar
      kinds={MEMORY_KINDS}
      view={view}
      onViewChange={onViewChange}
      query={typed}
      onQueryChange={setTyped}
      searchRef={searchRef}
    />
  );
}
