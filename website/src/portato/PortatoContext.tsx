import { MotionGate } from '@dashboard/components/arc-x/motion/use-entrance';
import { ArcProvider } from '@dashboard/components/arc/lib/arc-provider';
import { ArcLink } from '@dashboard/shell/arc-link';
import type { ComponentProps, ReactNode } from 'react';
import { Router } from 'react-router-dom';

const noop = (): void => {};

/** A router that never moves: every router link inside a mock renders `href="#"`. */
const STILL: ComponentProps<typeof Router>['navigator'] = {
  createHref: () => '#',
  go: noop,
  push: noop,
  replace: noop,
};

/**
 * What the app's parts need around them: a router (links and the active nav item), Arc's link component, and rich
 * motion closed unless `live`. PortatoScope adds the scope's element; a part drawn into a scope that is already in
 * the page takes this alone.
 */
export function PortatoContext({
  children,
  path = '/chat',
  live = false,
}: {
  children: ReactNode;
  path?: string;
  live?: boolean;
}) {
  return (
    <Router location={path} navigator={STILL} static>
      <ArcProvider link={ArcLink}>
        <MotionGate open={live}>{children}</MotionGate>
      </ArcProvider>
    </Router>
  );
}
