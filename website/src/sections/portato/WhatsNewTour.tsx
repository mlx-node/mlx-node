import { Button } from '@/components/arc/button/button';
import { FeatureTour } from '@dashboard/components/arc-x/feature-tour/feature-tour';
import { Pause, Play } from 'lucide-react';
import { useState, useSyncExternalStore, type FocusEvent } from 'react';
import { render } from 'virtual:island-html';

import { LiveScope } from '../../portato/LiveScope';
import { DOTS_LABEL, dotLabel, MORE_DEMOS, tourSteps } from '../../portato/whats-new';
import { IslandIds, withoutPreloads } from '../../ui/IslandIds';
import styles from './WhatsNew.module.css';

const LIVE = tourSteps(MORE_DEMOS, 'live');
const PAUSED = tourSteps(MORE_DEMOS, 'poster');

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
 * it shows each demo's poster frame and does not advance by itself.
 * The tour does not move on while focus is in it (the app's tour holds only for the pointer), so a dot that has focus
 * stays the current one. "Pause motion" holds every demo at its poster frame; it sits outside the tour, as the orbit's
 * does, so pressing it is not a focus that holds the tour by itself.
 */
export default function WhatsNewTour() {
  const live = useSyncExternalStore(
    subscribe,
    () => true,
    () => false,
  );
  const [paused, setPaused] = useState(false);
  const [focused, setFocused] = useState(false);
  const onBlur = (event: FocusEvent<HTMLDivElement>): void => {
    if (!event.currentTarget.contains(event.relatedTarget)) setFocused(false);
  };
  return (
    <IslandIds name="whats-new">
      <div className={styles.tour} data-js-only="" onFocus={() => setFocused(true)} onBlur={onBlur}>
        {live ? (
          <LiveScope>
            <FeatureTour
              steps={paused ? PAUSED : LIVE}
              autoPlay={!paused && !focused}
              dotsLabel={DOTS_LABEL}
              dotLabel={dotLabel}
            />
          </LiveScope>
        ) : (
          <div style={CONTENTS} suppressHydrationWarning dangerouslySetInnerHTML={{ __html: stillHtml() }} />
        )}
      </div>
      <div className={styles.controls} data-js-only="">
        <Button
          type="button"
          className={styles.pause}
          variant="ghost"
          size="sm"
          onClick={() => setPaused((value) => !value)}
        >
          {paused ? (
            <Play size={14} strokeWidth={1.75} aria-hidden="true" />
          ) : (
            <Pause size={14} strokeWidth={1.75} aria-hidden="true" />
          )}
          {paused ? 'Resume motion' : 'Pause motion'}
        </Button>
      </div>
    </IslandIds>
  );
}
