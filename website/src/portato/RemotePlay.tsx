import { REMOTE_PAIR_END, REMOTE_SWITCH_END, RemotePair, RemoteSwitch } from '@dashboard/shell/remote-demo';
import { useEffect } from 'react';
import { createPortal, flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';

/**
 * PICTURE marks the Remote section's two pictures (sections/Remote.tsx); SLOT is each demo's place inside the app's
 * `.portato` scope. MOVING lets the app's own CSS animations and transitions run inside the pictures (portato.css stops
 * them everywhere else).
 */
const PICTURE = 'data-remote-play';
const SLOT = 'data-remote-demo';
const MOVING = 'data-portato-play';

/** The share of the pictures that must be on screen before they play. */
const SEEN = 0.3;
/** Every frame moves on the What's new tour's 40 ms grid (TOUR_TICK). */
const TICK = 40;
/** The pause between the pairing demo's last frame and the switching demo's first move. */
const BETWEEN_MS = 400;
/** The time the last frame's own fades take before the app's transitions are stopped again. */
const SETTLE_MS = 600;

const PLAY_MS = REMOTE_PAIR_END + BETWEEN_MS + REMOTE_SWITCH_END;

function Demos(props: { pair: Element; change: Element; at: number }) {
  const switchTime = Math.min(REMOTE_SWITCH_END, Math.max(0, props.at - REMOTE_PAIR_END - BETWEEN_MS));
  return (
    <>
      {createPortal(<RemotePair time={Math.min(REMOTE_PAIR_END, props.at)} />, props.pair)}
      {createPortal(<RemoteSwitch time={switchTime} />, props.change)}
    </>
  );
}

/**
 * The Remote section's island. It draws nothing itself. The server HTML holds both demos at their last frame. Once the
 * page is idle, if the pictures are below the window, the app's own demo components take the place of that HTML at
 * their first frame; when the pictures are seen, the pairing demo plays, then the switching demo, once each, and both
 * rest on the same last frames the server drew. Pictures already on screen or above it are left as they are, so
 * nothing jumps under the reader. With reduced motion nothing plays.
 */
export default function RemotePlay() {
  useEffect(() => {
    let stop: (() => void) | undefined;
    let gone = false;
    // A microtask, still before the next paint: flushSync inside an effect does not flush.
    queueMicrotask(() => {
      if (!gone) stop = play();
    });
    return () => {
      gone = true;
      stop?.();
    };
  }, []);
  return null;
}

function play(): (() => void) | undefined {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return undefined;
  const picture = document.querySelector<HTMLElement>(`[${PICTURE}]`);
  if (picture === null || picture.getBoundingClientRect().top < window.innerHeight) return undefined;
  const pair = picture.querySelector(`[${SLOT}="pair"]`);
  const change = picture.querySelector(`[${SLOT}="switch"]`);
  if (pair === null || change === null) return undefined;

  const served = [pair, change].map((slot) => ({ slot, nodes: [...slot.childNodes] }));
  for (const { slot } of served) slot.replaceChildren();
  const root = createRoot(document.createElement('div'));
  const draw = (at: number): void => root.render(<Demos pair={pair} change={change} at={at} />);
  flushSync(() => draw(0));

  let raf = 0;
  let settle = 0;
  let stopped = false;
  const observer = new IntersectionObserver(
    (entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      observer.disconnect();
      picture.setAttribute(MOVING, '');
      const start = performance.now();
      let drawn = 0;
      const tick = (now: number): void => {
        if (stopped) return;
        const at = Math.min(PLAY_MS, Math.floor((now - start) / TICK) * TICK);
        if (at !== drawn) draw((drawn = at));
        if (at < PLAY_MS) raf = requestAnimationFrame(tick);
        else settle = window.setTimeout(() => picture.removeAttribute(MOVING), SETTLE_MS);
      };
      raf = requestAnimationFrame(tick);
    },
    // A picture taller than the window never shows 30 % of itself in a short window, so the share is of the smaller.
    { threshold: Math.min(SEEN, (SEEN * window.innerHeight) / Math.max(1, picture.offsetHeight)) },
  );
  observer.observe(picture);

  return () => {
    stopped = true;
    observer.disconnect();
    cancelAnimationFrame(raf);
    clearTimeout(settle);
    root.unmount();
    for (const { slot, nodes } of served) slot.replaceChildren(...nodes);
    picture.removeAttribute(MOVING);
  };
}
