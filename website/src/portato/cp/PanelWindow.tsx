import { MotionGate } from '@dashboard/components/arc-x/motion/use-entrance';
import { ArcProvider } from '@dashboard/components/arc/lib/arc-provider';
import shellStyles from '@dashboard/shell/app-shell.module.css';
import { ArcLink } from '@dashboard/shell/arc-link';
import { Sidebar } from '@dashboard/shell/sidebar';
import { TitleBar } from '@dashboard/shell/title-bar';
import type { ShellStatus } from '@dashboard/shell/use-shell-status';
import type { ComponentProps, CSSProperties, ReactNode } from 'react';
import { Router } from 'react-router-dom';

import { cp } from './answers';
import '../portato.css';

const noop = (): void => {};
const STILL: ComponentProps<typeof Router>['navigator'] = {
  createHref: () => '#',
  go: noop,
  push: noop,
  replace: noop,
};

const engine = cp.live.processes[0]!;
/** The sidebar's status line, as `useShellStatus` builds it from the live snapshot: one Chat answer is running. */
const STATUS: ShellStatus = {
  engine: 'running',
  primary: {
    port: engine.port,
    modelCount: engine.models.length,
    inFlight: engine.models.reduce((sum, model) => sum + model.inFlight, 0),
  },
  runningDownloads: cp.downloads.jobs.length,
  connected: true,
  chat: { running: engine.turns.length, waiting: 0 },
};
const SHELL_STYLE = { '--sidebar-w': '208px', height: 'auto', minHeight: 0 } as CSSProperties;
const MAIN_STYLE: CSSProperties = { overflow: 'hidden', scrollbarGutter: 'auto' };

export type PanelForm = 'window' | 'page';

export interface PanelWindowProps {
  /** The app path the page is at, with its query. */
  path: string;
  crumbs: ReadonlyArray<{ label: string; to?: string }>;
  /** `window`: title bar, sidebar and page. `page`: the page alone (narrow figure). */
  form: PanelForm;
  children: ReactNode;
}

/** The Control Panel around one page, drawn still: a static router at the page's path, no entrance motion, inert. */
export function PanelWindow({ path, crumbs, form, children }: PanelWindowProps) {
  return (
    <Router location={path} navigator={STILL} static>
      <ArcProvider link={ArcLink}>
        <MotionGate open={false}>
          <div className="portato" inert data-portato-mock="" data-cp-root="" data-cp-form={form}>
            {form === 'window' ? (
              <div data-shell="" className={shellStyles.shell} style={SHELL_STYLE} data-sidebar="expanded">
                <TitleBar
                  crumbs={[...crumbs]}
                  narrow={false}
                  rail={false}
                  insetTrafficLights
                  onToggleSidebar={noop}
                  onSearch={noop}
                />
                <Sidebar status={STATUS} rail={false} />
                <main data-scroll-root="" className={shellStyles.main} style={MAIN_STYLE}>
                  <div className={shellStyles.pageFrame}>{children}</div>
                </main>
              </div>
            ) : (
              <div style={{ background: 'var(--background)' }}>{children}</div>
            )}
          </div>
        </MotionGate>
      </ArcProvider>
    </Router>
  );
}
