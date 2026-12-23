/** The one way Personal names a day and a moment in words. Without React, so that the Arc parts use it too. */

import { dayWords as dayWordsIn, momentWords as momentWordsIn, zoneOf } from '../../../../src/personal/zone-time.js';

/**
 * "today", "yesterday", "tomorrow", "Friday" for the six days on each side, else "Fri, Jan 1, 2027", with the year only
 * when it is another one. `zone`: without it the one of this window.
 */
export function dayWords(at: number, now: number, zone: string = zoneOf(null)): string {
  return dayWordsIn(at, now, zone);
}

/** "today at 17:00", "Friday at 08:00", "Tue, Dec 29 at 08:00". */
export function momentWords(at: number, now: number, zone: string = zoneOf(null)): string {
  return momentWordsIn(at, now, zone);
}
