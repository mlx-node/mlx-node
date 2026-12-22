// Adapted from use-today of the Arc item calendar (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { useMemo, useSyncExternalStore } from 'react';

import { dayOfClock, dayText, parseDay, type Day } from './calendar-day';

/** Reads the clock again after midnight, and when the window or the tab comes back. */
function subscribe(notify: () => void): () => void {
  let timer = 0;
  const schedule = (): void => {
    const now = new Date();
    const midnight = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1);
    timer = window.setTimeout(
      () => {
        notify();
        schedule();
      },
      midnight.getTime() - now.getTime() + 1000,
    );
  };
  schedule();
  document.addEventListener('visibilitychange', notify);
  window.addEventListener('focus', notify);
  return () => {
    window.clearTimeout(timer);
    document.removeEventListener('visibilitychange', notify);
    window.removeEventListener('focus', notify);
  };
}

const read = (): string => dayText(dayOfClock(new Date()));

/** Today on this computer's clock; it follows the date over midnight. */
export function useToday(): Day {
  const key = useSyncExternalStore(subscribe, read);
  return useMemo(() => parseDay(key) ?? dayOfClock(new Date()), [key]);
}
