import { createContext, useCallback, useContext, useRef } from 'react';

import { placesOwnScroll } from '../lib/stick-to-bottom';

/** The `<main data-scroll-root>` element: the only page scroller. Null outside the shell (tests, `/welcome`). */
export const ScrollRootContext = createContext<HTMLElement | null>(null);

export function useScrollRoot(): HTMLElement | null {
  return useContext(ScrollRootContext);
}

/** The box over the page scroller, for what covers a page and leaves the sidebar and Peek free. Null outside the shell. */
export const CoverContext = createContext<HTMLElement | null>(null);

export function useCover(): HTMLElement | null {
  return useContext(CoverContext);
}

export type NavigationKind = 'push' | 'pop';

/**
 * Scroll positions per history entry. `remember(key)` records where the scroll root stands for the entry being left;
 * `settle(kind, key)` puts a new page at the top (push) or where its entry was left (pop).
 */
export function useScrollMemory(root: HTMLElement | null): {
  remember: (key: string) => void;
  settle: (kind: NavigationKind, key: string) => void;
} {
  const saved = useRef(new Map<string, number>());
  const remember = useCallback(
    (key: string) => {
      if (root !== null) saved.current.set(key, root.scrollTop);
    },
    [root],
  );
  const settle = useCallback(
    (kind: NavigationKind, key: string) => {
      // The swap settles after the new page's layout effects; a thread there has already placed itself.
      if (root === null || placesOwnScroll(root)) return;
      root.scrollTop = kind === 'pop' ? (saved.current.get(key) ?? 0) : 0;
    },
    [root],
  );
  return { remember, settle };
}
