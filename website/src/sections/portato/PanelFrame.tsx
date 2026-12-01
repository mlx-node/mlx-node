import { lazy, Suspense, useEffect, useState } from 'react';

const PanelViews = lazy(() => import('@/portato/cp/PanelViews'));

/** The frame page's one island. The pictures need a browser (chart widths, a canvas), so the server HTML is empty. */
export default function PanelFrame() {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  return mounted ? (
    <Suspense fallback={null}>
      <PanelViews />
    </Suspense>
  ) : null;
}
