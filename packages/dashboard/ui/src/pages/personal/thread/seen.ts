import { useEffect, useRef, useState } from 'react';

import { markRead } from '../../../lib/personal/writes';
import { type Looking, onCover } from './looking';

/** On the screen this long, a card was read. */
export const READ_MS = 1_000;
/** After a write that failed. */
const AGAIN_MS = 30_000;

/**
 * Marks the new cards under `box` as read once each one was on the screen for a second in front of the user, half of it
 * or half a window of it. `keep` names the new cards that are drawn now; `under` and `covered` are how much of the
 * window the rows over the thread and the message box take.
 */
export function useReadWhenSeen(
  root: HTMLElement | null,
  box: HTMLElement | null,
  { looking, keep, under, covered }: { looking: Looking; keep: string; under: number; covered: number },
): void {
  const [round, setRound] = useState(0);
  const waitUntil = useRef(0);

  useEffect(() => {
    if (root === null || box === null || keep === '' || typeof IntersectionObserver !== 'function') return;
    const inView = new Map<string, number>();
    const asked = new Set<string>();
    let timer: ReturnType<typeof setTimeout> | null = null;

    const settle = (): void => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
      if (!looking.isLooking(box)) return;
      const now = Date.now();
      const due: string[] = [];
      let next = Infinity;
      for (const [id, since] of inView) {
        if (asked.has(id)) continue;
        const at = Math.max(since + READ_MS, waitUntil.current);
        if (at <= now) due.push(id);
        else next = Math.min(next, at);
      }
      if (due.length > 0) {
        for (const id of due) asked.add(id);
        markRead(due).catch(() => {
          waitUntil.current = Date.now() + AGAIN_MS;
          setRound((count) => count + 1);
        });
      }
      if (next < Infinity) timer = setTimeout(settle, next - now);
    };

    const observer = new IntersectionObserver(
      (entries) => {
        for (const { target, isIntersecting, intersectionRatio, intersectionRect } of entries) {
          const id = target.getAttribute('data-message') ?? '';
          const isSeen =
            isIntersecting && (intersectionRatio >= 0.5 || intersectionRect.height >= root.clientHeight / 2);
          if (!isSeen) inView.delete(id);
          else if (!inView.has(id)) inView.set(id, Date.now());
        }
        settle();
      },
      { root, rootMargin: `-${under}px 0px -${covered}px 0px`, threshold: [0, 0.1, 0.25, 0.5, 0.75, 1] },
    );
    for (const card of box.querySelectorAll('[data-message][data-unread]')) observer.observe(card);

    // A card that waited behind a sheet or another window, or for a user who was away, was not read meanwhile.
    const again = (): void => {
      if (looking.isLooking(box)) for (const id of inView.keys()) inView.set(id, Date.now());
      settle();
    };
    const ends = [looking.onBack(again), onCover(box, again)];
    return () => {
      observer.disconnect();
      for (const end of ends) end();
      if (timer !== null) clearTimeout(timer);
    };
  }, [root, box, looking, keep, under, covered, round]);
}

interface Visit {
  start: number;
  /** The card under "New since". */
  from: string | null;
  isChosen: boolean;
}

/**
 * The first card that was new when the user came to the page, or came back to its window. What comes while they look is
 * no news. `clear` takes the line away.
 */
export function useNewSince(
  unread: readonly { id: string; at: number }[],
  looking: Looking,
): { from: string | null; clear: () => void } {
  const [visit, setVisit] = useState<Visit>(() => ({ start: Date.now(), from: null, isChosen: false }));
  const first = unread.find(({ at }) => at <= visit.start);
  if (!visit.isChosen && first !== undefined) setVisit({ ...visit, from: first.id, isChosen: true });
  useEffect(
    () =>
      looking.onBack(() => {
        if (looking.isLooking()) setVisit(({ from }) => ({ start: Date.now(), from, isChosen: false }));
      }),
    [looking],
  );
  return {
    from: visit.from,
    clear: () => setVisit((now) => ({ ...now, from: null, isChosen: true })),
  };
}
