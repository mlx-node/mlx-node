import { shell } from '@/data/portato-run';
import shellStyles from '@dashboard/shell/app-shell.module.css';
import { Sidebar } from '@dashboard/shell/sidebar';
import { TitleBar } from '@dashboard/shell/title-bar';
import type { CSSProperties, ReactNode } from 'react';

import { PortatoScope } from './PortatoScope';
import { noop } from './still';

/** The sidebar's two widths in the app (shell/app-shell.tsx EXPANDED_WIDTH_PX and RAIL_WIDTH_PX). */
const SHELL_STYLE = { '--sidebar-w': '208px' } as CSSProperties;
const RAIL_STYLE = { '--sidebar-w': '52px' } as CSSProperties;

/**
 * The app's one scroller, held still: a picture has nothing to scroll to, and the gutter it keeps for a scroll bar
 * would differ from browser to browser.
 */
const MAIN_STYLE: CSSProperties = { overflow: 'hidden', scrollbarGutter: 'auto' };

export interface AppWindowProps {
  /** The conversation's title: the last crumb of the title bar. */
  title: string;
  /** The window's height in CSS px: what the app's `100vh` rules read. */
  height: number;
  /** The sidebar is closed to its icons. */
  rail?: boolean;
  /** The page: the chat frame. */
  children: ReactNode;
}

/**
 * Portato's window around the Chat page, built from the app's own shell parts the way shell/app-shell.tsx puts them
 * together: the title bar, the sidebar with its status line, and the main area that holds the page.
 */
export function AppWindow({ title, height, rail = false, children }: AppWindowProps) {
  return (
    <PortatoScope vh={height} path="/chat">
      <div
        data-shell=""
        className={shellStyles.shell}
        style={rail ? RAIL_STYLE : SHELL_STYLE}
        data-sidebar={rail ? 'rail' : 'expanded'}
      >
        <TitleBar
          crumbs={[{ label: 'Chat', to: '/chat' }, { label: title }]}
          narrow={false}
          rail={rail}
          // The pictures are of the macOS window. Left to itself the bar reads the navigator of what renders it, the
          // Workers runtime at build time (not a Mac), and drops the traffic-light gap and the ⌘ key.
          insetTrafficLights
          onToggleSidebar={noop}
          onSearch={noop}
        />
        <Sidebar status={shell.status} rail={rail} />
        <main data-scroll-root="" className={shellStyles.main} style={MAIN_STYLE}>
          <div className={shellStyles.pageFrame}>
            <div className="min-w-0">{children}</div>
          </div>
        </main>
      </div>
    </PortatoScope>
  );
}
