import { type RefObject, useEffect, useRef, useState } from 'react';

import { useScrollRoot } from '../../../shell/scroll-root';

/** A row is open by then. */
const GROWS_MS = 700;
const SPACE = 16;

export interface Arrival {
  /** The box with the lists. */
  root: RefObject<HTMLDivElement | null>;
  /** Goes to a row as soon as it is there. */
  arrive: (id: string) => void;
  /** The user opened or closed a row here, so the page stays where it is. */
  byHand: (id: string | null) => void;
  focus: (id: string) => boolean;
  /** While a row grows for its form, the page moves up with it, as far as the title of the row stays. */
  makeRoom: (id: string) => void;
}

/**
 * Brings the row of a job into view with the keyboard on it: for a link to it, and for one that was just made or turned
 * on again.
 */
export function useArrival(openId: string | null): Arrival {
  const root = useRef<HTMLDivElement>(null);
  const scrollRoot = useScrollRoot();
  const known = useRef<string | null>(null);
  const [awaited, setAwaited] = useState<string | null>(null);

  // A row that leaves one list for another is in both for a moment: the inert one is on its way out.
  const rowOf = (id: string): HTMLElement | undefined =>
    [...(root.current?.querySelectorAll<HTMLElement>('[data-row]') ?? [])].find(
      (row) => row.dataset.row === id && row.closest('[inert]') === null,
    );
  const focus = (id: string): boolean => {
    const row = rowOf(id);
    // The form of a row takes the focus by itself.
    if (row !== undefined && row.querySelector('form') === null) {
      row.querySelector<HTMLElement>('h3 button')?.focus({ preventScroll: true });
    }
    return row !== undefined;
  };

  useEffect(() => {
    if (known.current === openId) return;
    known.current = openId;
    if (openId !== null) setAwaited(openId);
  }, [openId]);
  useEffect(() => {
    if (awaited === null || !focus(awaited)) return;
    rowOf(awaited)?.scrollIntoView({ block: 'start' });
    setAwaited(null);
  });

  return {
    root,
    arrive: setAwaited,
    byHand: (id) => {
      known.current = id;
    },
    focus,
    makeRoom: (id) => {
      const row = rowOf(id);
      if (row === undefined || scrollRoot === null) return;
      const top = Number.parseFloat(getComputedStyle(row).scrollMarginTop) || SPACE;
      const follow = new ResizeObserver(() => {
        const box = row.getBoundingClientRect();
        const page = scrollRoot.getBoundingClientRect();
        const hidden = box.bottom + SPACE - page.bottom;
        const room = box.top - page.top - top;
        if (hidden > 0 && room > 0) scrollRoot.scrollBy({ top: Math.min(hidden, room), behavior: 'instant' });
      });
      follow.observe(row);
      setTimeout(() => follow.disconnect(), GROWS_MS);
    },
  };
}
