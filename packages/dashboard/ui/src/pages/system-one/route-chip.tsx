import type { ReactElement } from 'react';

import { SwapText } from '../../components/arc-x/swap-text/swap-text';
import type { RouteKind } from '../../lib/system-one';
import styles from './system-one.module.css';

export type RouteChipTone = 'success' | 'warning' | 'danger' | 'neutral';

/** Where an answer goes, in the tones of the page: auto lanes green, review amber, Auto-No red, missing gray. */
export function routeChipOf(route: RouteKind, decide: boolean): { label: string; tone: RouteChipTone } {
  if (route === 'auto-yes') return { label: 'Auto-Yes', tone: 'success' };
  if (route === 'auto-no') return { label: 'Auto-No', tone: 'danger' };
  if (route === 'auto') return { label: decide ? 'Auto-route' : 'Auto-accept', tone: 'success' };
  if (route === 'missing') return { label: 'Missing', tone: 'neutral' };
  return { label: 'Review', tone: 'warning' };
}

/** A route chip whose label crossfades and whose tone eases when a threshold moves the answer to another lane. */
export function RouteChip({ route, decide }: { route: RouteKind; decide: boolean }): ReactElement {
  const chip = routeChipOf(route, decide);
  return (
    <span className={styles.routeChip} data-tone={chip.tone}>
      <SwapText text={chip.label} />
    </span>
  );
}
