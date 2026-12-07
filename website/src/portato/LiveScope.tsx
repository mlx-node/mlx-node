import type { ReactNode } from 'react';

import { LIVE_ATTRIBUTE } from './portal.site';
import { PortatoContext } from './PortatoContext';
import './portato.css';

/**
 * The app's scope for a part the reader uses, in an island: not a picture, so not inert, with rich motion open, and
 * the app's own transitions run in it (portato.css stops them elsewhere).
 */
export function LiveScope({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <PortatoContext live>
      <div className={className === undefined ? 'portato' : `portato ${className}`} {...{ [LIVE_ATTRIBUTE]: '' }}>
        {children}
      </div>
    </PortatoContext>
  );
}
