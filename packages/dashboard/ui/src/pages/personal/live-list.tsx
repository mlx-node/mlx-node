import { CloudOff } from 'lucide-react';
import type { ReactElement, ReactNode } from 'react';

import { NoticeLine } from '../../components/arc-x/notice-line/notice-line';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords, withDetail } from '../../lib/personal/problem-words';
import type { Live } from '../../lib/personal/resource';
import styles from './live-list.module.css';

export interface LiveListProps<T> {
  live: Live<T>;
  isEmpty: (data: T) => boolean;
  empty: { title: string; description: string; icon?: ReactNode; action?: ReactNode };
  /** Says which list did not load: "The notes did not load". */
  failed?: string;
  /** What stands there while nothing is loaded. Default: four rows. */
  placeholder?: ReactNode;
  children: (data: T) => ReactNode;
}

function Again({ live }: { live: Live<unknown> }): ReactElement {
  return (
    <Button size="sm" variant="secondary" loading={live.isRefreshing} onClick={live.reload}>
      {PERSONAL.load.again}
    </Button>
  );
}

const ROWS = (
  <div className={styles.rows}>
    <Placeholder height="3rem" radius="control" />
    <Placeholder height="3rem" radius="control" />
    <Placeholder height="3rem" radius="control" />
    <Placeholder height="3rem" radius="control" />
  </div>
);

/** Why a list did not load, with Try again: a line over its old rows, or in their place when there are none. */
export function LoadProblem({
  live,
  title = PERSONAL.load.title,
}: {
  live: Live<unknown>;
  /** What did not load: "The notes did not load". */
  title?: string;
}): ReactNode {
  if (live.error === null) return null;
  if (live.data !== null) {
    const text = withDetail(`${title}.`, live.error);
    return <NoticeLine tone="warning" text={text} action={<Again live={live} />} wrap />;
  }
  return (
    <EmptyState
      icon={<CloudOff size={20} strokeWidth={1.75} />}
      title={title}
      description={problemWords(live.error)}
      action={<Again live={live} />}
    />
  );
}

/** A list in each of its states: loading, failed, empty, and shown, with a line above old rows that did not load again. */
export function LiveList<T>({
  live,
  isEmpty,
  empty,
  failed = PERSONAL.load.title,
  placeholder = ROWS,
  children,
}: LiveListProps<T>): ReactElement {
  const { data, error } = live;
  if (data === null) {
    if (error !== null) return <LoadProblem live={live} title={failed} />;
    return (
      <div aria-busy="true">
        <span className="sr-only">{PERSONAL.loading}</span>
        {placeholder}
      </div>
    );
  }
  return (
    <div className={styles.root}>
      <LoadProblem live={live} title={failed} />
      {isEmpty(data) ? <EmptyState {...empty} /> : children(data)}
    </div>
  );
}

/** Loads the next page of a list, while there is one. */
export function ShowMore({
  live,
  label = PERSONAL.more,
}: {
  live: Live<{ hasMore: boolean }>;
  label?: string;
}): ReactNode {
  if (live.data?.hasMore !== true) return null;
  return (
    <div className={styles.more}>
      <Button size="sm" variant="secondary" loading={live.isLoadingMore} onClick={live.loadMore}>
        {live.isLoadingMore ? PERSONAL.loadingMore : label}
      </Button>
    </div>
  );
}
