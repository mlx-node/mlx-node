import { type ReactElement, useEffect, useState, useSyncExternalStore } from 'react';

import { UndoToast, type UndoEntry } from '../../../components/arc-x/undo-toast/undo-toast';
import type { PersonalJob } from '../../../lib/personal/types';
import { restoreJob } from '../../../lib/personal/writes';
import { ROUTINES_PAGE } from './routines-strings';

/** Back on the page after this long, what was deleted before is no news. */
const KEPT_MS = 30_000;

interface Removed extends UndoEntry {
  at: number;
}

let removed: readonly Removed[] = [];
const listeners = new Set<() => void>();

function show(next: readonly Removed[]): void {
  removed = next;
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Offers Undo for a job that was deleted. It outlives a look at another tab. */
export function offerUndo(job: Pick<PersonalJob, 'id' | 'kind'>): void {
  show([...removed.filter(({ key }) => key !== job.id), { key: job.id, kind: job.kind, at: Date.now() }]);
}

function drop(keys: ReadonlySet<string>): void {
  show(removed.filter(({ key }) => !keys.has(key)));
}

async function bringBack(entries: readonly Removed[]): Promise<void> {
  const answers = await Promise.allSettled(entries.map(({ key }) => restoreJob(key)));
  // Those that are back need no second try.
  drop(new Set(entries.filter((_, i) => answers[i]!.status === 'fulfilled').map(({ key }) => key)));
  const failure = answers.find((answer) => answer.status === 'rejected');
  if (failure !== undefined) throw failure.reason;
}

/** The toast for what was just deleted here. */
export function RemovedJobs(): ReactElement | null {
  const entries = useSyncExternalStore(subscribe, () => removed);
  const [isFresh, setFresh] = useState(false);
  useEffect(() => {
    const since = Date.now() - KEPT_MS;
    if (removed.some(({ at }) => at < since)) show(removed.filter(({ at }) => at >= since));
    setFresh(true);
  }, []);
  return (
    <UndoToast
      entries={isFresh ? entries : []}
      kinds={ROUTINES_PAGE.undo}
      onUndo={bringBack}
      onClose={(closed) => drop(new Set(closed.map(({ key }) => key)))}
    />
  );
}
