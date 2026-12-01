import { MotionGate } from '@dashboard/components/arc-x/motion/use-entrance';
import { ArcProvider } from '@dashboard/components/arc/lib/arc-provider';
import { ArcLink } from '@dashboard/shell/arc-link';
import type { ComponentProps, CSSProperties, ReactNode } from 'react';
import { Router } from 'react-router-dom';

import styles from './PortatoScope.module.css';
import './portato.css';

const noop = (): void => {};

/** A router that never moves: every router link inside a mock renders `href="#"`. */
const STILL: ComponentProps<typeof Router>['navigator'] = {
  createHref: () => '#',
  go: noop,
  push: noop,
  replace: noop,
};

export interface PortatoScopeProps {
  children: ReactNode;
  /** Bento cells: 12 px of room around the component, on the cell's panel (sections/PortatoBento). */
  sheet?: boolean;
  /** A sheet that takes its box's height, a column: its last child sits at the bottom (a pane's message box). */
  fill?: boolean;
  /** A window mock: the height the app's `100vh` rules use, in CSS px. */
  vh?: number;
  /** The app's current path; it marks the nav item. */
  path?: string;
}

/**
 * The one element the app's stylesheets are scoped to (src/build/portato-scope.ts), with what the app's parts need
 * around them: a router (links and the active nav item), Arc's link component, and rich motion closed, so every part
 * draws its final state in the server HTML. A picture of the app: inert, so nothing inside takes focus or a click.
 */
export function PortatoScope({ children, sheet = false, fill = false, vh, path = '/chat' }: PortatoScopeProps) {
  const style = vh === undefined ? undefined : ({ '--portato-vh': `${vh}px` } as CSSProperties);
  return (
    <Router location={path} navigator={STILL} static>
      <ArcProvider link={ArcLink}>
        <MotionGate open={false}>
          <div
            className={sheet ? `portato ${styles.sheet}` : 'portato'}
            inert
            data-portato-mock=""
            data-fill={fill ? '' : undefined}
            style={style}
          >
            {children}
          </div>
        </MotionGate>
      </ArcProvider>
    </Router>
  );
}
