import SegmentedControl from '@/components/arc/segmented-control/segmented-control';
import {
  cpHash,
  HEIGHT_GUESS,
  isCpView,
  PAGE_MAX,
  PAGE_MIN,
  WINDOW_FROM,
  windowWidth,
  type CpForm,
  type CpSize,
  type CpView,
} from '@/portato/cp/protocol';
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react';

import figure from '../../portato/MockFigure.module.css';
import styles from './PanelTour.module.css';

const VIEWS: Array<{ value: CpView; label: string; caption: string; aria: string }> = [
  {
    value: 'overview',
    label: 'Overview',
    caption: 'Overview. Engine status, a year of token use, and the last 24 hours.',
    aria: 'The Overview page of the Control Panel, with example data.',
  },
  {
    value: 'metrics',
    label: 'Metrics',
    caption: 'Metrics, Summary tab. Decode speed per day for each model, and where the time of a turn goes.',
    aria: 'The Metrics page of the Control Panel on its Summary tab, with example data.',
  },
  {
    value: 'speed',
    label: 'Speed',
    caption:
      'Metrics, Speed tab. Time to first token, prefill and decode speed, how the turns of 7 days spread, and prefill time against prompt size.',
    aria: 'The Metrics page of the Control Panel on its Speed tab, with example data.',
  },
  {
    value: 'speculation',
    label: 'Speculation',
    caption:
      'Metrics, Speculation tab. Both models decode with their DFlash2 draft: tokens kept per cycle, and the share of drafts kept at each position.',
    aria: 'The Metrics page of the Control Panel on its Speculation tab, with example data.',
  },
  {
    value: 'session',
    label: 'Session',
    caption:
      'A recorded Work session of seven turns: the agent fixed the CI of a pull request and waited for the run, then merged the pull request when asked. Speeds and times are scaled to the current engine (PR #456); the steps and tokens are as recorded.',
    aria: "A session page of the Control Panel with a turn's timeline, from a recorded session.",
  },
  {
    value: 'models',
    label: 'Models',
    caption:
      'Models. The two installed models and their DFlash2 drafts, their use over 30 days, and the recommended catalog.',
    aria: 'The Models page of the Control Panel, with example data.',
  },
  {
    value: 'engine',
    label: 'Engine',
    caption:
      'Engine, while a Chat answer is written. Output rate, memory, the turn in flight, the loaded models, the KV block pool and the last hour.',
    aria: 'The Engine page of the Control Panel during a turn, with example data.',
  },
];
const OPTIONS = VIEWS.map(({ value, label }) => ({ value, label }));
const FIRST_SRC = `/panel-frame${cpHash('overview', 'window')}`;

/**
 * The frame's layout width W for a box width B: the view's window (1120, or 1280 for Engine), or the page between its
 * minimum and 720 (its minimum when that is wider).
 */
function layoutWidth(view: CpView, form: CpForm, box: number): number {
  if (form === 'window') return windowWidth(view);
  return Math.min(Math.max(PAGE_MAX, PAGE_MIN[view]), Math.max(PAGE_MIN[view], Math.floor(box)));
}

/** The frame's window when it holds /panel-frame (not the empty document a lazy frame starts with). */
function frameWindow(frame: HTMLIFrameElement | null): Window | null {
  const win = frame?.contentWindow ?? null;
  if (win === null || win.location.href === 'about:blank' || win.document.readyState === 'loading') return null;
  return win;
}

/**
 * Seven Control Panel views drawn with the app's own components (design 2). They live in /panel-frame, which is
 * framed here and scaled as a whole, because the charts and the heatmap measure themselves and a scaled box would
 * make them draw at the wrong size. The frame is a picture: inert, out of the tab order and hidden from assistive
 * technology; the wrapper carries one label for it.
 */
export function PanelTour() {
  const [view, setView] = useState<CpView>('overview');
  const [box, setBox] = useState<number | null>(null);
  const [heights, setHeights] = useState<Partial<Record<string, number>>>({});
  const [loaded, setLoaded] = useState(false);
  const stage = useRef<HTMLDivElement>(null);
  const frame = useRef<HTMLIFrameElement>(null);

  const form: CpForm = box === null || box >= WINDOW_FROM ? 'window' : 'page';
  const width = layoutWidth(view, form, box ?? windowWidth(view));
  const scale = box === null ? 1 : Math.min(1, box / width);
  const height = heights[`${view}-${form}`] ?? HEIGHT_GUESS[form][view];
  const at = VIEWS.find((item) => item.value === view)!;

  useLayoutEffect(() => {
    const node = stage.current;
    if (!node) return;
    const measure = (): void => setBox(node.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const record = useCallback((size: CpSize) => {
    setHeights((current) => {
      const key = `${size.view}-${size.form}`;
      return current[key] === size.height ? current : { ...current, [key]: size.height };
    });
  }, []);

  // What the frame drew before this script listened (it may load before the page hydrates).
  const pull = useCallback(() => {
    const root = frameWindow(frame.current)?.document.querySelector<HTMLElement>('[data-cp-root]');
    const drawn = root?.dataset;
    if (drawn === undefined || drawn.cpHeight === undefined || drawn.cpView === undefined) return;
    if (!isCpView(drawn.cpView)) return;
    record({ view: drawn.cpView, form: drawn.cpForm === 'page' ? 'page' : 'window', height: Number(drawn.cpHeight) });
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
      if (detail !== null && typeof detail === 'object' && isCpView(detail.view)) record(detail);
    };
    const onLoad = (): void => {
      setLoaded(true);
      theme();
      pull();
    };
    node.addEventListener('cp-size', onSize);
    node.addEventListener('load', onLoad);
    if (frameWindow(node)) onLoad();
    const observer = new MutationObserver(theme);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => {
      node.removeEventListener('cp-size', onSize);
      node.removeEventListener('load', onLoad);
      observer.disconnect();
    };
  }, [pull, record, theme]);

  // A replace, so a switch adds no entry to the page's history.
  useEffect(() => {
    const win = loaded ? frameWindow(frame.current) : null;
    const want = cpHash(view, form);
    if (win && win.location.hash !== want) win.location.replace(`${win.location.pathname}${want}`);
  }, [loaded, view, form]);

  const ready = box !== null;
  const boxStyle: CSSProperties = ready
    ? { width: width * scale, height: height * scale }
    : ({ '--h': height, '--w': width } as CSSProperties);
  return (
    <div className={styles.tour} data-js-only="">
      <SegmentedControl
        label="Page"
        options={OPTIONS}
        value={view}
        onValueChange={(value) => {
          if (isCpView(value)) setView(value);
        }}
        className={styles.switch}
      />
      <figure className={styles.figure}>
        <div ref={stage} className={styles.stage} role="img" aria-label={at.aria}>
          <div className={`${figure.frame} ${styles.box}`} style={boxStyle} data-ready={ready ? '' : undefined}>
            <iframe
              ref={frame}
              src={FIRST_SRC}
              title="Control Panel pictures"
              inert
              tabIndex={-1}
              aria-hidden="true"
              loading="lazy"
              className={styles.frame}
              style={{ width, height, transform: `scale(${String(scale)})` }}
            />
          </div>
        </div>
        <figcaption className={figure.caption}>{at.caption}</figcaption>
      </figure>
    </div>
  );
}
