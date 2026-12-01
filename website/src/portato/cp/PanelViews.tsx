// The Control Panel pictures, drawn inside /panel-frame. The page that frames it picks the view and the form in the
// hash (`#view=metrics&frame=page`) and reads the drawn height from a `cp-size` event on its iframe element.
// Only PanelFrame imports this file, and only lazily: its chunk (`PanelViews-*.js`) is the one client script that may
// hold the app's code, and check-portato-mock holds it to that.
import { ensureModelColors, resetModelColors } from '@dashboard/lib/model-colors';
import Overview from '@dashboard/pages/overview';
import { MotionGlobalConfig } from 'motion/react';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';

import { cp } from './answers';
import { EngineView } from './EngineView';
import { seedLiveHistory } from './live.mock';
import { MetricsView } from './MetricsView';
import { ModelsView } from './ModelsView';
import { PanelWindow, type PanelForm } from './PanelWindow';
import { readHash, type CpSize, type CpView } from './protocol';
import { SessionView } from './SessionView';
import './PanelViews.css';

// A picture never moves; this realm is the frame's own, so the site's motion is not touched.
MotionGlobalConfig.skipAnimations = true;
resetModelColors();
ensureModelColors(cp.meta.models.map((model) => model.id));
seedLiveHistory();

const SESSION = `/sessions/${cp.meta.sessionId}`;
const SESSION_TITLE = cp.session.session.title;
const AT: Record<CpView, { path: string; crumbs: Array<{ label: string; to?: string }> }> = {
  overview: { path: '/', crumbs: [{ label: 'Overview' }] },
  metrics: { path: '/metrics', crumbs: [{ label: 'Metrics' }] },
  speed: { path: '/metrics?tab=speed', crumbs: [{ label: 'Metrics' }] },
  speculation: { path: '/metrics?tab=speculation', crumbs: [{ label: 'Metrics' }] },
  session: {
    path: `${SESSION}?turn=${String(cp.meta.timelineTurn)}`,
    crumbs: [{ label: 'Sessions', to: '/sessions' }, { label: SESSION_TITLE }],
  },
  models: { path: '/models', crumbs: [{ label: 'Models' }] },
  engine: { path: '/engine', crumbs: [{ label: 'Engine' }] },
};

function Page({ view }: { view: CpView }) {
  switch (view) {
    case 'overview':
      return <Overview />;
    case 'metrics':
      return <MetricsView tab="summary" />;
    case 'speed':
      return <MetricsView tab="speed" />;
    case 'speculation':
      return <MetricsView tab="speculation" />;
    case 'session':
      return <SessionView turn={cp.meta.timelineTurn} />;
    case 'models':
      return <ModelsView />;
    case 'engine':
      return <EngineView />;
  }
}

function useHash(): { view: CpView; form: PanelForm } {
  const [state, setState] = useState(() => readHash(location.hash));
  useEffect(() => {
    const update = (): void => setState(readHash(location.hash));
    window.addEventListener('hashchange', update);
    update();
    return () => window.removeEventListener('hashchange', update);
  }, []);
  return state;
}

export default function PanelViews() {
  const { view, form } = useHash();
  const root = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const node = root.current?.querySelector<HTMLElement>('[data-cp-root]');
    if (!node) return;
    const report = (): void => {
      const detail: CpSize = { view, form, height: Math.ceil(node.getBoundingClientRect().height) };
      node.dataset.cpView = view;
      node.dataset.cpHeight = String(detail.height);
      window.frameElement?.dispatchEvent(new CustomEvent('cp-size', { detail }));
    };
    report();
    const observer = new ResizeObserver(report);
    observer.observe(node);
    return () => observer.disconnect();
  }, [view, form]);
  return (
    <div ref={root} data-cp-view={view}>
      <PanelWindow key={`${view}-${form}`} path={AT[view].path} crumbs={AT[view].crumbs} form={form}>
        <Page view={view} />
      </PanelWindow>
    </div>
  );
}
