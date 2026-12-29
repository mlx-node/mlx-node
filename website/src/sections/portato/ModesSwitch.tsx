import { motionX } from '@dashboard/components/arc-x/motion/motion';
import { useStaticMotion } from '@dashboard/components/arc-x/motion/use-static-motion';
import SegmentedControl, { type Segment } from '@dashboard/components/arc/segmented-control/segmented-control';
import { CHAT } from '@dashboard/lib/chat-strings';
import { animate, type AnimationPlaybackControls } from 'motion/react';
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react';

import {
  CAPTION_ATTRIBUTE,
  MODES_ATTRIBUTE,
  OFF_ATTRIBUTE,
  PLAY_ATTRIBUTE,
  SCENE,
  VIEW_ATTRIBUTE,
  type FigureMode,
} from '../../portato/modes';
import { LIVE_ATTRIBUTE } from '../../portato/portal.site';
import { IslandIds } from '../../ui/IslandIds';
import '../../portato/portato.css';
import styles from './ModesSwitch.module.css';

/** The options of the app's ModeSwitch (pages/chat/thread-bar.tsx), with no conversation running. */
const OPTIONS: Segment[] = (['chat', 'work'] as const).map((value) => ({
  value,
  label: value === 'work' ? CHAT.modeWork : CHAT.modeChat,
}));

/** The time each window stays before the picture switches to the other, until the reader picks one. */
const AUTO_MS = 10_000;

/** The windows' own switches: hidden once the live one covers them, so its moving selection is the only one. */
const STATIC_SWITCH = `[${VIEW_ATTRIBUTE}] [role='group'][aria-label='${CHAT.mode}']`;

const other = (mode: FigureMode): FigureMode => (mode === 'chat' ? 'work' : 'chat');

/** Every window and caption shows `mode`'s, at rest. */
function settle(parts: HTMLElement[], mode: FigureMode): void {
  for (const part of parts) {
    part.style.opacity = '';
    part.style.zIndex = '';
    const own = part.getAttribute(VIEW_ATTRIBUTE) ?? part.getAttribute(CAPTION_ATTRIBUTE);
    part.toggleAttribute(OFF_ATTRIBUTE, own !== mode);
    // A hidden window starts its play again the next time it is shown.
    if (own !== mode) part.removeAttribute(PLAY_ATTRIBUTE);
  }
}

/**
 * From `from` to `to`. The incoming window fades in over the outgoing one, which stays whole under it: both draw the
 * same title bar and sidebar, so those do not flicker. The captions cross. Reduced motion: at once.
 */
function show(
  figure: Element,
  from: FigureMode,
  to: FigureMode,
  still: boolean,
  running: AnimationPlaybackControls[],
): void {
  for (const controls of running.splice(0)) controls.stop();
  const views = [...figure.querySelectorAll<HTMLElement>(`[${VIEW_ATTRIBUTE}]`)];
  const captions = [...figure.querySelectorAll<HTMLElement>(`[${CAPTION_ATTRIBUTE}]`)];
  const parts = [...views, ...captions];
  settle(parts, from);
  if (still || from === to) {
    settle(parts, to);
    return;
  }
  const incoming = views.filter((view) => view.getAttribute(VIEW_ATTRIBUTE) === to);
  if (to === 'work') {
    for (const view of incoming) {
      // A style pass without the attribute, so that a quick switch back plays from the start too.
      void view.offsetWidth;
      view.setAttribute(PLAY_ATTRIBUTE, '');
    }
  }
  const captionIn = captions.filter((caption) => caption.getAttribute(CAPTION_ATTRIBUTE) === to);
  const captionOut = captions.filter((caption) => caption.getAttribute(CAPTION_ATTRIBUTE) === from);
  for (const part of [...incoming, ...captionIn]) part.removeAttribute(OFF_ATTRIBUTE);
  for (const view of incoming) view.style.zIndex = '1';
  const enter = motionX.page.in;
  const fade = animate(incoming, { opacity: [0, 1] }, { duration: enter.duration, ease: [...enter.ease] });
  const out = animate(captionOut, { opacity: [1, 0] }, { duration: motionX.swap.out.duration });
  const rise = animate(
    captionIn,
    { opacity: [0, 1] },
    { duration: motionX.swap.in.duration, ease: [...motionX.swap.in.ease] },
  );
  running.push(fade, out, rise);
  void Promise.all([fade, out, rise]).then(() => settle(parts, to));
}

/**
 * The switch of the picture of both modes (ModesFigure): the app's own Chat and Work control, live, drawn over the window's
 * switch at its place and scale (on a narrow page, above the phone). It switches the two pictures and their
 * captions. Until the reader uses it, the picture switches by itself every 10 seconds; it holds while the pointer is
 * over the picture or the focus is in it, while the picture is off screen and while the tab is hidden, and each hold
 * ends with a full 10 seconds. The Work picture plays once each time it is shown: the waiting command is allowed on the
 * phone and the run ends. With reduced motion it never switches by itself and the command keeps waiting. Without
 * JavaScript the picture shows Chat and no live switch.
 */
export default function ModesSwitch() {
  const [mode, setMode] = useState<FigureMode>('chat');
  const [place, setPlace] = useState<CSSProperties | null>(null);
  const still = useStaticMotion();
  const anchor = useRef<HTMLDivElement | null>(null);
  const shown = useRef<FigureMode>('chat');
  const chosen = useRef(false);
  const running = useRef<AnimationPlaybackControls[]>([]);
  const stillRef = useRef(still);
  stillRef.current = still;

  const go = useRef((to: FigureMode): void => {
    const figure = anchor.current?.closest(`[${MODES_ATTRIBUTE}]`);
    if (figure === null || figure === undefined || to === shown.current) return;
    show(figure, shown.current, to, stillRef.current, running.current);
    shown.current = to;
    setMode(to);
  }).current;

  // The live switch takes the place and the scale of the window's own switch.
  useLayoutEffect(() => {
    const box = anchor.current;
    const figure = box?.closest(`[${MODES_ATTRIBUTE}]`);
    if (box === null || figure === null || figure === undefined) return;
    const measure = (): void => {
      const target = [...figure.querySelectorAll<HTMLElement>(STATIC_SWITCH)].find(
        (node) => node.getBoundingClientRect().width > 0,
      );
      const scale = (target?.closest('[data-shell]')?.getBoundingClientRect().width ?? 0) / SCENE.window;
      if (target === undefined || scale === 0) return;
      const from = box.getBoundingClientRect();
      const at = target.getBoundingClientRect();
      setPlace({ left: (at.left - from.left) / scale, top: (at.top - from.top) / scale, zoom: scale });
    };
    measure();
    void document.fonts.ready.then(measure);
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    if (place === null) return;
    const figure = anchor.current?.closest(`[${MODES_ATTRIBUTE}]`);
    for (const node of figure?.querySelectorAll<HTMLElement>(STATIC_SWITCH) ?? []) node.style.visibility = 'hidden';
  }, [place]);

  useEffect(() => {
    if (still) return;
    const figure = anchor.current?.closest<HTMLElement>(`[${MODES_ATTRIBUTE}]`);
    if (figure === null || figure === undefined) return;
    let timer = 0;
    let hover = false;
    let focus = false;
    let seen = false;
    const held = (): boolean => chosen.current || hover || focus || !seen || document.hidden;
    const arm = (): void => {
      window.clearTimeout(timer);
      if (!held()) timer = window.setTimeout(fire, AUTO_MS);
    };
    const fire = (): void => {
      if (held()) return;
      go(other(shown.current));
      arm();
    };
    const enter = (): void => {
      hover = true;
      arm();
    };
    const leave = (): void => {
      hover = false;
      arm();
    };
    const focusIn = (): void => {
      focus = true;
      arm();
    };
    const focusOut = (event: FocusEvent): void => {
      if (event.relatedTarget instanceof Node && figure.contains(event.relatedTarget)) return;
      focus = false;
      arm();
    };
    const observer = new IntersectionObserver((entries) => {
      seen = entries.some((entry) => entry.isIntersecting);
      arm();
    });
    observer.observe(figure);
    figure.addEventListener('pointerenter', enter);
    figure.addEventListener('pointerleave', leave);
    figure.addEventListener('focusin', focusIn);
    figure.addEventListener('focusout', focusOut);
    document.addEventListener('visibilitychange', arm);
    return () => {
      window.clearTimeout(timer);
      observer.disconnect();
      figure.removeEventListener('pointerenter', enter);
      figure.removeEventListener('pointerleave', leave);
      figure.removeEventListener('focusin', focusIn);
      figure.removeEventListener('focusout', focusOut);
      document.removeEventListener('visibilitychange', arm);
    };
  }, [still, go]);

  const choose = (value: string): void => {
    if (value !== 'chat' && value !== 'work') return;
    chosen.current = true;
    go(value);
  };
  const control = <SegmentedControl label={CHAT.mode} options={OPTIONS} value={mode} onValueChange={choose} />;
  return (
    <IslandIds name="modes">
      <div className={styles.root} data-js-only="">
        <div className={`portato ${styles.scope} ${styles.narrow}`} {...{ [LIVE_ATTRIBUTE]: '' }}>
          {control}
        </div>
        <div ref={anchor} className={styles.wide}>
          <div
            className={`portato ${styles.scope} ${styles.place}`}
            style={place ?? { visibility: 'hidden' }}
            {...{ [LIVE_ATTRIBUTE]: '' }}
          >
            {control}
          </div>
        </div>
      </div>
    </IslandIds>
  );
}
