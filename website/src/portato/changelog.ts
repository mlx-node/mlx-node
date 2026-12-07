import { CHANGELOG, type ChangelogEntry, type DemoKey } from '@dashboard/lib/changelog';

import { CHANGELOG_HISTORY, type PastDemoKey } from '../data/changelog-history';

/** A demo the site can draw: the app's newest highlights' and the site's own. */
export type SiteDemoKey = DemoKey | PastDemoKey;

/** Every version, newest first: the app's newest entry, then the site's history. */
export const SITE_CHANGELOG: readonly ChangelogEntry<SiteDemoKey>[] = [...CHANGELOG, ...CHANGELOG_HISTORY];

/** The released entries, newest first: the `/changelog` list. */
export function releasedEntries(): ChangelogEntry<SiteDemoKey>[] {
  return SITE_CHANGELOG.filter((entry) => entry.date !== null);
}
