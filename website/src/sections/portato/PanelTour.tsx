import { motionTokens } from '@/components/arc/lib/motion-tokens';
import SegmentedControl from '@/components/arc/segmented-control/segmented-control';
import {
  cpHash,
  HEIGHT_GUESS,
  HEIGHT_SLACK,
  isCpView,
  PAGE_MAX,
  PAGE_MIN,
  WINDOW_FROM,
  WINDOW_WIDTH,
  type CpForm,
  type CpSize,
  type CpView,
} from '@/portato/cp/protocol';
import { animate, motion, useMotionValue, useReducedMotion } from 'motion/react';
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react';
import { flushSync } from 'react-dom';

import figure from '../../portato/MockFigure.module.css';
import styles from './PanelTour.module.css';

const VIEWS: Array<{ value: CpView; label: string; caption: string }> = [
  {
    value: 'overview',
    label: 'Overview',
    caption: 'Overview. Engine status as answers are written, a year of token use, and the last 24 hours.',
  },
  {
    value: 'metrics',
    label: 'Metrics',
    caption: 'Metrics, Summary tab. Decode speed per day for each model, and where the time of a turn goes.',
  },
  {
    value: 'speed',
    label: 'Speed',
    caption:
      'Metrics, Speed tab. Time to first token, prefill and decode speed, how the turns of 7 days spread, and prefill time against prompt size.',
  },
  {
    value: 'speculation',
    label: 'Speculation',
    caption:
      'Metrics, Speculation tab. Both models decode with their DFlash2 draft: tokens kept per cycle, and the share of drafts kept at each position.',
  },
  {
    value: 'session',
    label: 'Session',
    caption:
      'A recorded Work session of seven turns: the agent fixed the CI of a pull request and waited for the run, then merged the pull request when asked. Speeds and times are scaled to the current engine (PR #456); the steps and tokens are as recorded.',
  },
  {
    value: 'models',
    label: 'Models',
    caption:
      'Models. The two installed models and their DFlash2 drafts, their use over 30 days, and the recommended catalog.',
  },
  {
    value: 'engine',
    label: 'Engine',
    caption:
      'Engine, while Chat answers are written. Output rate, memory, the turn in flight, the loaded models, the KV block pool and the last hour.',
  },
];
const OPTIONS = VIEWS.map(({ value, label }) => ({ value, label }));
const FIRST_SRC = `/panel-frame${cpHash('overview', 'window')}`;
const CAPTION_ID = 'control-panel-caption';

/**
 * The frame's layout width W for a box width B: the window (1280), or the page between its minimum and 720 (its
 * minimum when that is wider).
 */
function layoutWidth(view: CpView, form: CpForm, box: number): number {
  if (form === 'window') return WINDOW_WIDTH;
  return Math.min(Math.max(PAGE_MAX, PAGE_MIN[view]), Math.max(PAGE_MIN[view], Math.floor(box)));
}

/** The width HEIGHT_GUESS was measured at. */
function guessWidth(view: CpView, form: CpForm): number {
  return form === 'window' ? WINDOW_WIDTH : PAGE_MIN[view];
}

const sizeKey = (view: CpView, form: CpForm, width: number): string => `${view}-${form}-${String(width)}`;

/** The frame's window when it holds /panel-frame (not the empty document a lazy frame starts with). */
function frameWindow(frame: HTMLIFrameElement | null): Window | null {
  const win = frame?.contentWindow ?? null;
  if (win === null || win.location.href === 'about:blank' || win.document.readyState === 'loading') return null;
  return win;
}

/**
 * The Control Panel, live: /panel-frame runs the app's own pages on example data in one document, framed here and
 * scaled as a whole (the charts and the heatmap measure themselves, and a scaled box would make them draw at the
 * wrong size). The frame takes the pointer and the keyboard like any part of the page.
 * The control above and the app's sidebar inside show one choice: a press here writes the frame's hash, and a
 * navigation inside comes back as a `cp-view` event. The frame is always as tall as its page, so nothing scrolls
 * inside; the box follows that height with Arc's `smooth` spring (panels), at once under reduced motion.
 */
export function PanelTour() {
  /** The view asked for (the control, the caption), and the one the frame draws now: a swap takes a moment. */
  const [view, setView] = useState<CpView>('overview');
  const [drawn, setDrawn] = useState<CpView>('overview');
  const [box, setBox] = useState<number | null>(null);
  const [heights, setHeights] = useState<Partial<Record<string, number>>>({});
  const [loaded, setLoaded] = useState(false);
  /** While the box shrinks, the frame still fills the height it leaves. */
  const [cover, setCover] = useState(0);
  const reduced = useReducedMotion() === true;
  const stage = useRef<HTMLDivElement>(null);
  const frame = useRef<HTMLIFrameElement>(null);

  const form: CpForm = box === null || box >= WINDOW_FROM ? 'window' : 'page';
  const widthOf = (item: CpView): number => layoutWidth(item, form, box ?? WINDOW_WIDTH);
  const scaleOf = (item: CpView): number => (box === null ? 1 : Math.min(1, box / widthOf(item)));
  const heightOf = (item: CpView): number => heights[sizeKey(item, form, widthOf(item))] ?? HEIGHT_GUESS[form][item];
  const at = VIEWS.find((item) => item.value === view)!;

  const boxHeight = heightOf(view) * scaleOf(view);
  const boxWidth = widthOf(view) * scaleOf(view);
  const width = widthOf(drawn);
  const scale = scaleOf(drawn);
  const height = Math.max(heightOf(drawn), Math.ceil(Math.max(boxHeight, cover) / scale));

  useLayoutEffect(() => {
    const node = stage.current;
    if (!node) return;
    const measure = (): void => setBox(node.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  // The box follows its height with Arc's `smooth` spring. The first height (the box is measured) and every height
  // under reduced motion are set at once. While the box shrinks, the frame keeps covering what it leaves.
  const ready = box !== null;
  const tall = useMotionValue(boxHeight);
  const placed = useRef(false);
  useLayoutEffect(() => {
    if (!ready) return;
    if (!placed.current || reduced) {
      placed.current = true;
      tall.jump(boxHeight);
      setCover(0);
      return;
    }
    const from = tall.get();
    if (boxHeight < from) setCover((now) => Math.max(now, from));
    const controls = animate(tall, boxHeight, { ...motionTokens.spring.smooth, onComplete: () => setCover(0) });
    return () => controls.stop();
  }, [ready, boxHeight, reduced, tall]);

  const record = useCallback((size: CpSize) => {
    setDrawn(size.view);
    setHeights((current) => {
      const key = sizeKey(size.view, size.form, size.width);
      const tallest = size.width === guessWidth(size.view, size.form) ? HEIGHT_GUESS[size.form][size.view] : undefined;
      const had = current[key];
      let height = size.height;
      // A live row is out for a moment: the page will be as tall as measured again, so the box stays.
      if (tallest !== undefined && height <= tallest && tallest - height <= HEIGHT_SLACK) height = tallest;
      else if (!size.settling && had !== undefined && height <= had && had - height <= HEIGHT_SLACK) height = had;
      return had === height ? current : { ...current, [key]: height };
    });
  }, []);

  // What the frame drew before this script listened (it may load before the page hydrates).
  const pull = useCallback(() => {
    const win = frameWindow(frame.current);
    const drawnNow = win?.document.querySelector<HTMLElement>('[data-cp-root]')?.dataset;
    if (win == null || drawnNow === undefined || drawnNow.cpHeight === undefined || drawnNow.cpView === undefined)
      return;
    if (!isCpView(drawnNow.cpView)) return;
    record({
      view: drawnNow.cpView,
      form: drawnNow.cpForm === 'page' ? 'page' : 'window',
      width: Number(drawnNow.cpWidth),
      height: Number(drawnNow.cpHeight),
      settling: true,
    });
  }, [record]);

  const theme = useCallback(() => {
    const doc = frameWindow(frame.current)?.document;
    const want = document.documentElement.dataset.theme;
    if (doc && want !== undefined && doc.documentElement.dataset.theme !== want)
      doc.documentElement.dataset.theme = want;
  }, []);

  useEffect(() => {
    const node = frame.current;
    if (!node) return;
    const onSize = (event: Event): void => {
      const detail = (event as CustomEvent<CpSize>).detail;
      // Before the next paint: a new page mounts unseen (its entrance starts at opacity 0), and the frame has its
      // width and height by the time it shows.
      if (detail !== null && typeof detail === 'object' && isCpView(detail.view)) flushSync(() => record(detail));
    };
    const onView = (event: Event): void => {
      const detail = (event as CustomEvent<string>).detail;
      if (isCpView(detail)) setView(detail);
    };
    const onLoad = (): void => {
      setLoaded(true);
      theme();
      pull();
    };
    node.addEventListener('cp-size', onSize);
    node.addEventListener('cp-view', onView);
    node.addEventListener('load', onLoad);
    if (frameWindow(node)) onLoad();
    const observer = new MutationObserver(theme);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => {
      node.removeEventListener('cp-size', onSize);
      node.removeEventListener('cp-view', onView);
      node.removeEventListener('load', onLoad);
      observer.disconnect();
    };
  }, [pull, record, theme]);

  // A replace of the hash alone: the frame's document stays, and a switch adds no entry to the page's history.
  useEffect(() => {
    const win = loaded ? frameWindow(frame.current) : null;
    const want = cpHash(view, form);
    if (win && win.location.hash !== want) win.location.replace(`${win.location.pathname}${want}`);
  }, [loaded, view, form]);

  return (
    <div className={styles.tour} data-js-only="">
      <SegmentedControl
        label="Control Panel page"
        options={OPTIONS}
        value={view}
        onValueChange={(value) => {
          if (isCpView(value)) setView(value);
        }}
        className={styles.switch}
      />
      <figure className={styles.figure}>
        <a className={styles.skip} href={`#${CAPTION_ID}`}>
          Skip the Control Panel window
        </a>
        <div ref={stage} className={styles.stage}>
          <motion.div
            className={`${figure.frame} ${styles.box}`}
            data-ready={ready ? '' : undefined}
            style={
              ready
                ? { width: boxWidth, height: tall }
                : ({ '--h': HEIGHT_GUESS.window[view], '--w': WINDOW_WIDTH } as CSSProperties)
            }
          >
            <iframe
              ref={frame}
              src={FIRST_SRC}
              title="Portato Control Panel, running on example data"
              loading="lazy"
              className={styles.frame}
              style={{ width, height, transform: `scale(${String(scale)})` }}
            />
          </motion.div>
        </div>
        <figcaption id={CAPTION_ID} tabIndex={-1} className={figure.caption}>
          {at.caption}
        </figcaption>
      </figure>
    </div>
  );
}
