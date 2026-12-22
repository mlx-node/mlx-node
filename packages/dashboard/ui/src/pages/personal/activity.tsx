import type { ReactElement } from 'react';

import { Panel } from '../../components/arc-x/panel/panel';
import { useActivity } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { useTimes } from '../../lib/personal/times';
import type { ActivityItem } from '../../lib/personal/types';
import { Page } from '../../shell/page';
import { LiveList, ShowMore } from './live-list';

/** Everything Personal did, newest first, by day. */
export default function Activity(): ReactElement {
  const activity = useActivity();
  const times = useTimes();
  const days = (items: readonly ActivityItem[]): Array<{ day: string; at: number; items: ActivityItem[] }> => {
    const groups = new Map<string, { day: string; at: number; items: ActivityItem[] }>();
    for (const item of items) {
      const day = times.date(item.at);
      const group = groups.get(day) ?? { day, at: item.at, items: [] };
      group.items.push(item);
      groups.set(day, group);
    }
    return [...groups.values()];
  };
  return (
    <Page>
      <LiveList live={activity} isEmpty={({ rows }) => rows.length === 0} empty={PERSONAL.activity.empty}>
        {({ rows }) =>
          days(rows).map(({ day, at, items }) => (
            <Panel key={day} title={times.dayLine(at)}>
              <ul className="grid gap-3">
                {items.map((item) => (
                  <li key={item.id} className="grid grid-cols-[3rem_minmax(0,1fr)] gap-x-2">
                    <span className="text-caption text-secondary tabular-nums">{times.clock(item.at)}</span>
                    <span className="grid gap-0.5">
                      <span className="text-body font-medium">{item.title}</span>
                      <span className="text-caption text-secondary">{item.detail}</span>
                    </span>
                  </li>
                ))}
              </ul>
            </Panel>
          ))
        }
      </LiveList>
      <ShowMore live={activity} />
    </Page>
  );
}
