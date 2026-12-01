// The Control Panel of /portato's tour, drawn inside /panel-frame as one live document: the app's pages on the app's
// router, at a location this file keeps (no URL of the app exists here). The page that frames it (PanelTour) and this
// file agree on protocol.ts:
// - the hash (`#view=metrics&frame=page`) is the view and the form the tour asks for; a change of it is a navigation;
// - a navigation made inside (the sidebar, a Metrics tab, a link of a page) writes the hash back and sends `cp-view`;
// - `cp-size` carries the drawn height of the page shown, so the tour can make the frame that tall.
// Only PanelFrame imports this file, and only lazily: its chunk (`PanelViews-*.js`) is the one client script that may
// hold the app's pages, and check-portato-mock holds it to that.
import { ensureModelColors, resetModelColors } from '@dashboard/lib/model-colors';
import Overview from '@dashboard/pages/overview';
import { MotionGlobalConfig } from 'motion/react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPath, parsePath } from 'react-router-dom';

import { cp } from './answers';
import { EngineView } from './EngineView';
import { seedLiveHistory, watchFeed } from './live.mock';
import { MetricsView } from './MetricsView';
import { ModelsView } from './ModelsView';
import { PanelWindow, type PanelForm, type PanelNavigator } from './PanelWindow';
import { cpHash, readHash, type CpSize, type CpView } from './protocol';
import { SessionView } from './SessionView';
import './PanelViews.css';

/** With reduced motion the frame is a still picture: no entrance, no swap motion, no replay. Read once, at load. */
const MOVING = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
// This realm is the frame's own, so the site's motion is not touched.
MotionGlobalConfig.skipAnimations = !MOVING;
resetModelColors();
ensureModelColors(cp.meta.models.map((model) => model.id));
seedLiveHistory();

const SESSION = `/sessions/${cp.meta.sessionId}`;
const SESSION_SEARCH = `?turn=${String(cp.meta.timelineTurn)}`;
const AT: Record<CpView, { pathname: string; search: string }> = {
  overview: { pathname: '/', search: '' },
  metrics: { pathname: '/metrics', search: '' },
  speed: { pathname: '/metrics', search: '?tab=speed' },
  speculation: { pathname: '/metrics', search: '?tab=speculation' },
  session: { pathname: SESSION, search: SESSION_SEARCH },
  models: { pathname: '/models', search: '' },
  engine: { pathname: '/engine', search: '' },
};
/** The app page each view is on: the three Metrics views are tabs of one page, so a switch between them swaps no page. */
const PAGE: Record<CpView, string> = {
  overview: 'overview',
  metrics: 'metrics',
  speed: 'metrics',
  speculation: 'metrics',
  session: 'session',
  models: 'models',
  engine: 'engine',
};

interface Place {
  pathname: string;
  search: string;
  hash: string;
  state: unknown;
  key: string;
}

/**
 * The view an app location is, or null when the tour draws nothing there (Chat, Cache, Settings, another Metrics tab,
 * another session). The Sessions list reads as the one session the tour has.
 */
function viewAt(pathname: string, search: string): CpView | null {
  switch (pathname) {
    case '/':
      // A row of the Overview's turn list opens the turn drawer, which the frame leaves out (turn-drawer.mock.tsx).
      return new URLSearchParams(search).has('turn') ? null : 'overview';
    case '/metrics': {
      const tab = new URLSearchParams(search).get('tab');
      if (tab === null || tab === 'summary') return 'metrics';
      return tab === 'speed' || tab === 'speculation' ? tab : null;
    }
    case '/sessions':
    case SESSION:
      return 'session';
    case '/models':
      return 'models';
    case '/engine':
      return 'engine';
    default:
      return null;
  }
}

let keys = 0;
function placeOf(view: CpView, search?: string): Place {
  keys += 1;
  return {
    ...AT[view],
    ...(search === undefined ? null : { search }),
    hash: '',
    state: null,
    key: `cp${String(keys)}`,
  };
}

function Page({ view }: { view: CpView }) {
  switch (PAGE[view]) {
    case 'overview':
      return <Overview />;
    case 'metrics':
      return <MetricsView />;
    case 'session':
      return <SessionView turn={cp.meta.timelineTurn} />;
    case 'models':
      return <ModelsView />;
    default:
      return <EngineView />;
  }
}

const noop = (): void => {};
/** A page settles within this long of a switch or a press: the app's longest motion here is 0.6 s. */
const SETTLE_MS = 1500;
export default function PanelViews() {
  const [form, setForm] = useState<PanelForm>(() => readHash(location.hash).form);
  const [place, setPlace] = useState<Place>(() => placeOf(readHash(location.hash).view));
  const view = viewAt(place.pathname, place.search) ?? 'overview';
  const measure = useRef<HTMLDivElement>(null);

  // The tour asks through the hash.
  useEffect(() => {
    const update = (): void => {
      const want = readHash(location.hash);
      setForm(want.form);
      setPlace((now) => (viewAt(now.pathname, now.search) === want.view ? now : placeOf(want.view)));
    };
    window.addEventListener('hashchange', update);
    update();
    return () => window.removeEventListener('hashchange', update);
  }, []);

  // The app asks through its router. A place outside the tour is not gone to.
  const navigator = useMemo((): PanelNavigator => {
    const go = (to: Parameters<PanelNavigator['push']>[0]): void => {
      const { pathname = '/', search = '' } = typeof to === 'string' ? parsePath(to) : to;
      const next = viewAt(pathname, search);
      if (next === null) return;
      setPlace((now) => {
        // A query the page itself keeps (the Overview's open figure) stays; a view's own query is the view.
        const kept = AT[next].search === '' ? search : AT[next].search;
        return now.pathname === AT[next].pathname && now.search === kept ? now : placeOf(next, kept);
      });
    };
    return {
      createHref: (to) => `#${typeof to === 'string' ? to : createPath(to)}`,
      go: noop,
      push: go,
      replace: go,
    };
  }, []);

  // A switch made inside goes back to the tour: the hash (a replace, so the page's history gets no entry) and an event.
  useLayoutEffect(() => {
    const now = readHash(location.hash);
    if (now.view === view && now.form === form) return;
    history.replaceState(null, '', cpHash(view, form));
    window.frameElement?.dispatchEvent(new CustomEvent<CpView>('cp-view', { detail: view }));
  }, [view, form]);

  // The height of the page shown. While a page leaves, the one drawn is still the old one: `data-cp-drawn` on it says
  // which, so the tour never takes one view's height for another's.
  const acted = useRef(performance.now());
  const report = useCallback((): void => {
    const node = measure.current;
    const root = node?.closest<HTMLElement>('[data-cp-root]');
    const drawn = node?.querySelector<HTMLElement>('[data-cp-drawn]')?.dataset.cpDrawn as CpView | undefined;
    if (node == null || root == null || drawn === undefined) return;
    const height = Math.ceil(node.getBoundingClientRect().bottom - root.getBoundingClientRect().top);
    const width = window.innerWidth;
    if (
      root.dataset.cpView === drawn &&
      root.dataset.cpHeight === String(height) &&
      root.dataset.cpWidth === String(width)
    )
      return;
    root.dataset.cpView = drawn;
    root.dataset.cpWidth = String(width);
    root.dataset.cpHeight = String(height);
    const detail: CpSize = {
      view: drawn,
      form: root.dataset.cpForm === 'page' ? 'page' : 'window',
      width,
      height,
      settling: performance.now() - acted.current < SETTLE_MS,
    };
    window.frameElement?.dispatchEvent(new CustomEvent('cp-size', { detail }));
  }, []);
  // What the reader does, and what the tour asks for: a height that changes right after is theirs, not the replay's.
  useEffect(() => {
    const act = (): void => {
      acted.current = performance.now();
    };
    const events = ['pointerdown', 'keydown', 'hashchange', 'resize'] as const;
    for (const name of events) window.addEventListener(name, act, true);
    return () => {
      for (const name of events) window.removeEventListener(name, act, true);
    };
  }, []);
  useLayoutEffect(() => {
    const node = measure.current;
    if (!node) return;
    report();
    const sizes = new ResizeObserver(report);
    sizes.observe(node);
    // A swap changes which view is drawn, and two pages can be as tall as each other: the swapped pages are this
    // node's children.
    const swaps = new MutationObserver(report);
    swaps.observe(node, { childList: true });
    return () => {
      sizes.disconnect();
      swaps.disconnect();
    };
  }, [report, form, view]);

  useEffect(() => (MOVING ? watchFeed() : undefined), []);

  // A link of a page that would land on the view shown changes nothing (a model's "Details" on the Models page).
  const goes = useCallback(
    (href: string, inPage: boolean): boolean => {
      const { pathname = '/', search = '' } = parsePath(href);
      const to = viewAt(pathname, search);
      return to !== null && !(inPage && to === view);
    },
    [view],
  );

  return (
    <PanelWindow
      location={place}
      navigator={navigator}
      form={form}
      page={PAGE[view]}
      moving={MOVING}
      measure={measure}
      goes={goes}
    >
      <div data-cp-drawn={view}>
        <Page view={view} />
      </div>
    </PanelWindow>
  );
}
