import type { ConfirmContent } from '../../components/arc-x/confirm-popover/confirm-popover';
import { shortNamespace, type StateCacheEntry } from '../../lib/cache-view';
import { formatBytes, formatNumber } from '../../lib/format';
import { deleteNamespace } from '../../lib/prefix-cache';
import { toast } from '../../lib/toast';
import type { PrefixCacheDeleteResult } from '../../lib/types';

const HELD_REASON = 'In use by a running engine. Unload the model or stop the engine first.';
const UNKNOWN_REASON = 'The lock cannot be checked on this system.';
const DELETE_UNAVAILABLE_REASON = 'Deleting caches from the dashboard is not available on this system.';
const WAITING_LOCK_REASON = 'Lock status is still loading for this cache folder.';

function plural(n: number, one: string, many: string): string {
  return n === 1 ? one : many;
}

export function deleteDisabledReason(entry: StateCacheEntry, canLock: boolean): string | undefined {
  if (entry.lock === 'held') return HELD_REASON;
  if (entry.lock === 'unknown') return UNKNOWN_REASON;
  if (!canLock) return DELETE_UNAVAILABLE_REASON;
  if (entry.parentRoot === null || entry.openedMs === null) return WAITING_LOCK_REASON;
  return undefined;
}

export interface StateCacheDeleteCallbacks {
  onDeleted: (parentRoot: string, namespace: string) => void;
  onReloadPrefix: () => void;
}

/** Generation-bound React key for a model cache's delete confirmation popover. */
export function stateCacheDeleteKey(entry: Pick<StateCacheEntry, 'canonicalRoot' | 'openedMs' | 'lock'>): string {
  return `${entry.canonicalRoot}:${String(entry.openedMs ?? '')}:${entry.lock}`;
}

export function stateCacheDeleteContent(
  entry: StateCacheEntry,
  results: Map<string, PrefixCacheDeleteResult>,
  callbacks: StateCacheDeleteCallbacks,
): ConfirmContent {
  const key = stateCacheDeleteKey(entry);
  const target = {
    root: entry.parentRoot,
    namespace: entry.namespace,
    openedMs: entry.openedMs,
  };
  const what = `${formatNumber(entry.files)} ${plural(entry.files, 'file', 'files')} · ${formatBytes(entry.bytes)}`;
  return {
    title: 'Delete this model cache?',
    description: (
      <>
        Removes {entry.complete ? '' : 'at least '}
        <span className="font-medium text-foreground">{what}</span> from{' '}
        <span className="font-mono">{shortNamespace(entry.namespace)}</span>. The next turn of its model prefills its
        whole prompt again. This cannot be undone.
      </>
    ),
    confirmLabel: 'Delete',
    workingLabel: 'Deleting…',
    successLabel: 'Deleted',
    tone: 'danger',
    errorTitle: 'Could not delete the cache',
    onConfirm: async () => {
      if (target.root === null || target.openedMs === null) {
        throw new Error(WAITING_LOCK_REASON);
      }
      try {
        results.set(key, await deleteNamespace(target.root, target.namespace, target.openedMs));
      } catch (err) {
        callbacks.onReloadPrefix();
        throw err;
      }
    },
    onDone: () => {
      const result = results.get(key);
      results.delete(key);
      if (target.root !== null) callbacks.onDeleted(target.root, target.namespace);
      if (result === undefined) return;
      const parts = [
        `${formatNumber(result.removed)} ${plural(result.removed, 'file', 'files')} removed`,
        `${formatBytes(result.freedBytes)} freed`,
      ];
      if (result.left > 0) {
        parts.push(`${formatNumber(result.left)} ${plural(result.left, 'folder', 'folders')} inside was left`);
      }
      toast.success('Deleted model cache', { description: parts.join(' · ') });
    },
  };
}
