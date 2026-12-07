import { FeatureTour } from '@dashboard/components/arc-x/feature-tour/feature-tour';
import { useSyncExternalStore } from 'react';
import { render } from 'virtual:island-html';

import { LiveScope } from '../../portato/LiveScope';
import { DOTS_LABEL, dotLabel, MORE_DEMOS, tourSteps } from '../../portato/whats-new';
import { IslandIds, withoutPreloads } from '../../ui/IslandIds';
import styles from './WhatsNew.module.css';

const LIVE = tourSteps(MORE_DEMOS, 'live');

const subscribe = (): (() => void) => () => {};
const CONTENTS = { display: 'contents' } as const;

/** The tour with each demo at its first frame, as HTML: the server's picture of the island. */
function stillHtml(): string {
  if (render === null) return '';
  const still = (
    <LiveScope>
      <FeatureTour steps={tourSteps(MORE_DEMOS, 'first')} autoPlay={false} dotsLabel={DOTS_LABEL} dotLabel={dotLabel} />
    </LiveScope>
  );
  return withoutPreloads(render(still));
}

/**
 * The `#more` section's island: the app's What's new tour with five of its demos. The server HTML holds each demo at
 * its first frame, and the browser keeps it unhydrated (the app's motion draws other styles there under reduced
 * motion); then the live tour takes its place and plays as in the app, only while it is on screen. With reduced motion
 * it shows each demo's poster frame and does not advance by itself. The tour holds while focus or the pointer is in
 * it (FeatureTour).
 */
export default function WhatsNewTour() {
  const live = useSyncExternalStore(
    subscribe,
    () => true,
    () => false,
  );
  return (
    <IslandIds name="whats-new">
      <div className={styles.tour} data-js-only="">
        {live ? (
          <LiveScope>
            <FeatureTour steps={LIVE} dotsLabel={DOTS_LABEL} dotLabel={dotLabel} />
          </LiveScope>
        ) : (
          <div style={CONTENTS} suppressHydrationWarning dangerouslySetInnerHTML={{ __html: stillHtml() }} />
        )}
      </div>
    </IslandIds>
  );
}
