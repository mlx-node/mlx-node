import {
  ChangelogFeed,
  type ChangelogMonth,
  type ChangelogRelease,
} from '@/components/arc/blocks/changelog-feed/changelog-feed';
import { REPO } from '@/data/links';
import { HighlightDemo } from '@/portato/HighlightDemo';
import { IslandIds } from '@/ui/IslandIds';
import { releasedEntries } from '@dashboard/lib/changelog';
import { useMemo } from 'react';

const MONTHS = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
];

/** `YYYY-MM-DD` as its parts; the data file writes every date this way. */
function dayParts(iso: string): { year: string; month: number; day: number } {
  const [year = '', month = '', day = ''] = iso.split('-');
  const monthNumber = Number(month);
  const dayNumber = Number(day);
  if (year.length !== 4 || !(monthNumber >= 1 && monthNumber <= 12) || !(dayNumber >= 1 && dayNumber <= 31))
    throw new Error(`changelog date is not YYYY-MM-DD: ${iso}`);
  return { year, month: monthNumber, day: dayNumber };
}

const versionId = (version: string) => `v${version.split('.').join('-')}`;

/** The released versions only: an entry without a date is not out yet. */
function build(stills: Record<string, string>): { releases: ChangelogRelease[]; months: ChangelogMonth[] } {
  const entries = releasedEntries();
  const years = new Set(entries.map((entry) => dayParts(entry.date ?? '').year));
  const months: ChangelogMonth[] = [];
  const releases = entries.map((entry): ChangelogRelease => {
    const iso = entry.date ?? '';
    const { year, month, day } = dayParts(iso);
    const name = MONTHS[month - 1] ?? '';
    const key = `${year}-${month < 10 ? '0' : ''}${month}`;
    if (!months.some((item) => item.key === key)) {
      const short = name.slice(0, 3);
      months.push({
        key,
        id: `month-${key}`,
        label: `${name} ${year}`,
        short: years.size > 1 ? `${short} ${year}` : short,
      });
    }
    return {
      id: versionId(entry.version),
      month: key,
      iso,
      date: `${name.slice(0, 3)} ${day}, ${year}`,
      title: `Portato ${entry.version}`,
      highlights: entry.highlights.map(({ title, text, demo }) => ({
        title,
        text,
        media: demo === undefined ? undefined : <HighlightDemo demo={demo} still={stills[demo] ?? ''} />,
      })),
      changes: entry.changes.map((change) => ({
        kind: change.type,
        text: change.text,
        link:
          change.pr === undefined
            ? undefined
            : { href: `${REPO}/pull/${change.pr}`, label: `#${change.pr}`, name: `Pull request ${change.pr}` },
      })),
    };
  });
  return { releases, months };
}

/**
 * The changelog list: filters, the month bar and every release. A highlight with a What's new demo draws it under its
 * text, from `stills`, its HTML made at build time (portato/highlight-stills.tsx). The page's 60 px header sits above
 * its sticky bar.
 */
export default function Changelog({ stills }: { stills: Record<string, string> }) {
  const { releases, months } = useMemo(() => build(stills), [stills]);
  const first = releases[releases.length - 1];
  return (
    <IslandIds name="changelog">
      <ChangelogFeed
        releases={releases}
        months={months}
        stickyTop={60}
        endNote={first ? `${first.title}, on ${first.date}, was the first release.` : undefined}
      />
    </IslandIds>
  );
}
