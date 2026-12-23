import { type ReactElement, useMemo, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';

import { ActivityFeed, type FeedFilter, type FeedItem } from '../../components/arc-x/activity-feed/activity-feed';
import { activityList } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { useResource } from '../../lib/personal/resource';
import { useTimes } from '../../lib/personal/times';
import type { ActivityFilter, ActivityItem, PersonalRun } from '../../lib/personal/types';
import { shownRun, type Wall, wallOf } from '../../lib/personal/wall-time';
import { undoBatch, undoChange } from '../../lib/personal/writes';
import { Page } from '../../shell/page';
import { RunSheet } from './activity/run-sheet';
import { jobAddress, messageAddress } from './addresses';
import { LoadProblem } from './live-list';

const FILTERS: readonly ActivityFilter[] = ['all', 'told', 'quiet', 'failed', 'memory'];

/** A change of a note is named by the note: what was done with it stands beside the name. */
function feedItem(item: ActivityItem, wall: Wall): FeedItem {
  const at = wall.shown(item.at);
  const run = item.run === null ? null : shownRun(item.run, wall);
  const text = item.change?.text.trim() ?? '';
  return text === '' ? { ...item, at, run } : { ...item, at, run, title: text, detail: '' };
}

/** The row shows the message of what an undo rejects with. */
async function inWords(call: () => Promise<unknown>): Promise<void> {
  try {
    await call();
  } catch (error) {
    throw new Error(problemWords(error), { cause: error });
  }
}

/** Everything Personal did, newest first, by day. */
export default function Activity(): ReactElement {
  const [params, setParams] = useSearchParams();
  const filter = FILTERS.find((value) => value === params.get('show')) ?? 'all';
  // Not `useActivity`: under a new filter the rows of the last one would be wrong.
  const live = useResource(activityList.of(filter));
  const navigate = useNavigate();
  const times = useTimes();
  const [run, setRun] = useState<PersonalRun | null>(null);

  const rows = live.data?.rows;
  const wall = useMemo(() => wallOf(times.zone), [times.zone]);
  const items = useMemo(() => rows?.map((item) => feedItem(item, wall)) ?? [], [rows, wall]);

  const showOnly = (next: FeedFilter): void =>
    setParams(
      (before) => {
        const all = new URLSearchParams(before);
        if (next === 'all') all.delete('show');
        else all.set('show', next);
        return all;
      },
      { replace: true },
    );

  return (
    <Page>
      <ActivityFeed
        items={items}
        filter={filter}
        onFilterChange={showOnly}
        now={wall.shown(times.now)}
        loading={live.isLoading}
        problem={live.error === null ? null : <LoadProblem live={live} title={PERSONAL.load.activity} />}
        hasMore={live.data?.hasMore ?? false}
        onMore={live.loadMore}
        loadingMore={live.isLoadingMore}
        onUndo={(change) => inWords(() => undoChange(change.id))}
        onUndoBatch={(batch) => inWords(() => undoBatch(batch))}
        onOpenSteps={({ id }) => setRun(rows?.find((item) => item.run?.id === id)?.run ?? null)}
        onOpenMessage={(id) => void navigate(messageAddress(id))}
        onOpenJob={(id) => void navigate(jobAddress(id))}
      />
      <RunSheet run={run} onClose={() => setRun(null)} />
    </Page>
  );
}
