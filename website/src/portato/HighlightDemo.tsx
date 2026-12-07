import type { DemoKey } from '@dashboard/lib/changelog';
import { useEffect, useRef } from 'react';

import styles from './HighlightDemo.module.css';

/** Whether a stage may play: motion allowed, and the stage below the window, so nothing jumps under the reader. */
function mayPlay(frame: HTMLElement): boolean {
  if (typeof IntersectionObserver === 'undefined') return false;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
  return frame.getBoundingClientRect().top >= window.innerHeight;
}

/**
 * A changelog highlight's demo, as the app's What's new window draws it, on a small stage. `still` is its HTML at the
 * poster frame, made at build time (highlight-stills.tsx). A stage below the window when the page runs goes back to
 * the first frame and plays once when it is seen, ending on the poster frame (highlight-play.tsx, loaded then); one
 * already on screen or above stays as it is, and with reduced motion nothing plays.
 */
export function HighlightDemo({ demo, still }: { demo: DemoKey; still: string }) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const frame = frameRef.current;
    if (frame === null || !mayPlay(frame)) return;
    let stop: (() => void) | undefined;
    let gone = false;
    void import('./highlight-play').then(({ playDemo }) => {
      if (!gone && mayPlay(frame)) stop = playDemo(demo, frame);
    });
    return () => {
      gone = true;
      stop?.();
    };
  }, [demo]);
  return <div ref={frameRef} className={styles.frame} aria-hidden="true" dangerouslySetInnerHTML={{ __html: still }} />;
}
