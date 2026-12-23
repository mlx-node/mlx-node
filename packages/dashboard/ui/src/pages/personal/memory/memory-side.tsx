import { type ReactElement, useEffect, useMemo } from 'react';

import { MemoryLearned } from '../../../components/arc-x/memory-notes/memory-learned';
import { MemoryLearn } from '../../../components/arc-x/memory-notes/memory-toolbar';
import { NoticeLine } from '../../../components/arc-x/notice-line/notice-line';
import { Panel } from '../../../components/arc-x/panel/panel';
import { Placeholder } from '../../../components/arc-x/placeholder/placeholder';
import { Button } from '../../../components/arc/button/button';
import { personalProblem } from '../../../lib/personal/api';
import { useChanges, useSettings } from '../../../lib/personal/lists';
import { useMinute } from '../../../lib/personal/minute';
import { problemDetail, problemWords } from '../../../lib/personal/problem-words';
import { useTimes } from '../../../lib/personal/times';
import type { NoteChange } from '../../../lib/personal/types';
import { saveSettings, undoBatch } from '../../../lib/personal/writes';
import { toast } from '../../../lib/toast';
import { MEMORY_PAGE } from './memory-strings';
import styles from './memory.module.css';

const words = MEMORY_PAGE.learned;
const WEEK_MS = 7 * 86_400_000;
/** Changes to look through; each change of a note reads all of them again. */
const MOST = 300;

/** What the agent, the writer and the tidy did. What the user did is no news to the user. */
function isLearned({ by, text }: NoteChange): boolean {
  return by !== 'person' && text !== '';
}

const refused = (error: unknown): Error =>
  new Error(personalProblem(error) === 'moved' ? words.moved : problemWords(error), { cause: error });

function Learned({
  onUndo,
  onOpen,
}: {
  onUndo: (change: NoteChange) => Promise<void>;
  onOpen: (noteId: string) => void;
}): ReactElement {
  const live = useChanges();
  const { zone } = useTimes();
  const since = useMinute() - WEEK_MS;
  const { data, error, isLoadingMore, loadMore } = live;
  const oldest = data?.rows.at(-1)?.at ?? 0;
  const wantsMore =
    data?.hasMore === true && data.rows.length < MOST && oldest > since && error === null && !isLoadingMore;
  useEffect(() => {
    if (wantsMore) loadMore();
  }, [wantsMore, oldest, loadMore]);
  const changes = useMemo(
    () =>
      (data?.rows ?? [])
        .filter((change) => change.at > since && isLearned(change))
        // A pin or another kind leaves the words as they were.
        .map((change) => (change.before === change.text ? { ...change, before: null } : change)),
    [data, since],
  );

  const failure =
    error === null ? null : (
      <div className={styles.failed}>
        <NoticeLine
          tone="warning"
          text={words.failed}
          wrap
          action={
            <Button size="sm" variant="ghost" loading={live.isRefreshing} onClick={live.reload}>
              {words.again}
            </Button>
          }
        />
      </div>
    );
  if (data === null)
    return (
      failure ?? (
        <div className={styles.learnedLoading} role="status" aria-label={words.loading} aria-busy="true">
          <Placeholder width="70%" />
          <Placeholder width="52%" />
          <Placeholder width="61%" />
        </div>
      )
    );
  return (
    <>
      {failure}
      <MemoryLearned
        changes={changes}
        zone={zone}
        limit={3}
        onOpen={onOpen}
        onUndo={async ({ id }) => {
          const change = data.rows.find((row) => row.id === id);
          if (change === undefined) return;
          try {
            await onUndo(change);
          } catch (reason) {
            throw refused(reason);
          }
        }}
        onUndoBatch={async (batch) => {
          try {
            await undoBatch(batch);
          } catch (reason) {
            throw refused(reason);
          }
        }}
      />
    </>
  );
}

/** Beside the notes: whether new ones are made, and what the last seven days brought. */
export function MemorySide(props: {
  onUndo: (change: NoteChange) => Promise<void>;
  onOpen: (noteId: string) => void;
}): ReactElement {
  const settings = useSettings();
  return (
    <Panel padding="none" className={styles.side}>
      <MemoryLearn
        on={settings.data?.learn ?? true}
        disabled={settings.data === null}
        onChange={(learn) => {
          saveSettings({ learn }).catch((error: unknown) => {
            toast.error(MEMORY_PAGE.learnFailed, { description: problemDetail(error) });
          });
        }}
      />
      <Learned {...props} />
    </Panel>
  );
}
