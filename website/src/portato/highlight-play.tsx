import type { DemoKey } from '@dashboard/lib/changelog';
import { createPortal, flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';

import { HIGHLIGHT_SLOT, HIGHLIGHT_STAGE } from './highlight-marks';
import { PortatoContext } from './PortatoContext';
import { demoFrame, posterTime } from './whats-new';

/** Lets the app's own CSS transitions run on the stage while it plays (portato.css stops them elsewhere). */
const MOVING = 'data-portato-play';
/** Every frame moves on the What's new tour's 40 ms grid (TOUR_TICK). */
const TICK = 40;
/** The share of the stage that must be on screen before it plays. */
const SEEN = 0.5;
/** The time the last frame's own fades take before the app's transitions are stopped again. */
const SETTLE_MS = 600;

/**
 * Plays a demo in its still's place once the stage is seen, from its first frame to its poster frame. Loaded on demand
 * by HighlightDemo, so the app's demos ship only to a page that plays one.
 */
export function playDemo(demo: DemoKey, frame: HTMLElement): (() => void) | undefined {
  const stage = frame.querySelector<HTMLElement>(`[${HIGHLIGHT_STAGE}]`);
  const slot = frame.querySelector<HTMLElement>(`[${HIGHLIGHT_SLOT}]`);
  if (stage === null || slot === null) return undefined;

  const poster = posterTime(demo);
  const served = [...slot.childNodes];
  // The slot's HTML is React's (dangerouslySetInnerHTML), so the demo goes into a box of its own inside it.
  const holder = document.createElement('div');
  holder.style.display = 'contents';
  slot.replaceChildren(holder);
  const root = createRoot(document.createElement('div'));
  const draw = (at: number): void =>
    root.render(createPortal(<PortatoContext>{demoFrame(demo, at)}</PortatoContext>, holder));
  flushSync(() => draw(0));

  let raf = 0;
  let settle = 0;
  const observer = new IntersectionObserver(
    (entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      observer.disconnect();
      stage.setAttribute(MOVING, '');
      const start = performance.now();
      let drawn = 0;
      const tick = (now: number): void => {
        const at = Math.min(poster, Math.floor((now - start) / TICK) * TICK);
        if (at !== drawn) draw((drawn = at));
        if (at < poster) raf = requestAnimationFrame(tick);
        else settle = window.setTimeout(() => stage.removeAttribute(MOVING), SETTLE_MS);
      };
      raf = requestAnimationFrame(tick);
    },
    { threshold: SEEN },
  );
  observer.observe(frame);
  return () => {
    observer.disconnect();
    cancelAnimationFrame(raf);
    clearTimeout(settle);
    root.unmount();
    slot.replaceChildren(...served);
    stage.removeAttribute(MOVING);
  };
}
