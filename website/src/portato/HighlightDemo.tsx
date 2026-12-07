import type { DemoKey } from '@dashboard/lib/changelog';
import { useEffect, useRef } from 'react';

import styles from './HighlightDemo.module.css';

/** Whether a stage may play: motion allowed, and the stage below the window, so nothing jumps under the reader. */
function mayPlay(frame: HTMLElement): boolean {
  if (typeof IntersectionObserver === 'undefined') return false;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
  return frame.getBoundingClientRect().top >= window.innerHeight;
}

/** A stage loads its player when it comes within one window height below the window. */
const NEAR = '0px 0px 100% 0px';

/**
 * A changelog highlight's demo, as the app's What's new window draws it, on a small stage. `still` is its HTML at the
 * poster frame, made at build time (highlight-stills.tsx). A stage below the window when the page runs loads the
 * player (highlight-play.tsx) as it nears the window, goes back to the first frame and plays once when it is seen,
 * ending on the poster frame; one already on screen or above stays as it is, a player that fails to load leaves the
 * poster, and with reduced motion nothing plays.
 */
export function HighlightDemo({ demo, still }: { demo: DemoKey; still: string }) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const frame = frameRef.current;
    if (frame === null || !mayPlay(frame)) return;
    let stop: (() => void) | undefined;
    let gone = false;
    const near = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        near.disconnect();
        void import('./highlight-play').then(
          ({ playDemo }) => {
            if (!gone && mayPlay(frame)) stop = playDemo(demo, frame);
          },
          () => {},
        );
      },
      { rootMargin: NEAR },
    );
    near.observe(frame);
    return () => {
      gone = true;
      near.disconnect();
      stop?.();
    };
  }, [demo]);
  return <div ref={frameRef} className={styles.frame} aria-hidden="true" dangerouslySetInnerHTML={{ __html: still }} />;
}
