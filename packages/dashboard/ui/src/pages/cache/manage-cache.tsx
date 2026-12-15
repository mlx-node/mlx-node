import { useRef, useState, useSyncExternalStore, type FormEvent, type ReactElement } from 'react';
import { Link } from 'react-router-dom';

import { ConfirmPopover, type ConfirmContent } from '../../components/arc-x/confirm-popover/confirm-popover';
import { Panel } from '../../components/arc-x/panel/panel';
import { Rule } from '../../components/arc-x/rule/rule';
import { SwapText } from '../../components/arc-x/swap-text/swap-text';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { Input } from '../../components/arc/input/input';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { mutate } from '../../lib/api';
import type { CacheScopeId, StateCacheEntry, UnifiedCacheEntry } from '../../lib/cache-view';
import { getConnectionGeneration, subscribeConnection } from '../../lib/connection';
import { errMessage } from '../../lib/errors';
import { toast } from '../../lib/toast';
import type { CacheDiskLimit, PrefixCacheDeleteResult } from '../../lib/types';
import { useJson } from '../../lib/use-api';
import { deleteDisabledReason, stateCacheDeleteContent, stateCacheDeleteKey } from './state-cache-delete';

export type EvictDays = 1 | 7 | 30;

const EVICT_OPTIONS: Segment[] = [
  { value: '1', label: '1 day' },
  { value: '7', label: '7 days' },
  { value: '30', label: '30 days' },
];

function evictDaysOf(value: string): EvictDays | null {
  return value === '1' ? 1 : value === '7' ? 7 : value === '30' ? 30 : null;
}

export interface ManageCacheProps {
  scopeId: CacheScopeId;
  selectedEntry: UnifiedCacheEntry | null;
  pagedObjects: number;
  canLock: boolean;
  loading: boolean;
  evictDays: EvictDays;
  evictPreviewText: string;
  announced: string;
  evictDisabled: boolean;
  clearDisabled: boolean;
  evictContent: ConfirmContent;
  clearContent: ConfirmContent;
  onEvictDaysChange: (days: EvictDays) => void;
  onDeleted: (parentRoot: string, namespace: string) => void;
  onReloadPrefix: () => void;
}

function lockStatusNote(entry: StateCacheEntry, canLock: boolean): string {
  if (entry.lock === 'held') {
    return 'This model cache is in use by a running engine. Unload the model or stop the engine first.';
  }
  if (entry.lock === 'unknown') return 'The lock cannot be checked on this system, so deletion is disabled.';
  if (!canLock) return 'Deleting caches from the dashboard is not available on this system.';
  if (entry.parentRoot === null || entry.openedMs === null)
    return 'Lock status is still loading for this cache folder.';
  return 'This model cache is idle and can be deleted. The next turn of its model prefills again.';
}

export function ManageCache(props: ManageCacheProps): ReactElement {
  const {
    scopeId,
    selectedEntry,
    pagedObjects,
    canLock,
    loading,
    evictDays,
    evictPreviewText,
    announced,
    evictDisabled,
    clearDisabled,
    evictContent,
    clearContent,
    onEvictDaysChange,
    onDeleted,
    onReloadPrefix,
  } = props;

  const showLimit = scopeId === 'all' || selectedEntry?.kind === 'state';
  const selectedState = selectedEntry?.kind === 'state' ? selectedEntry : null;
  const showFullPaged = scopeId === 'paged' || (!loading && scopeId === 'all' && pagedObjects > 0);
  const showEmptyPagedLine = !loading && scopeId === 'all' && pagedObjects === 0;

  const connectionGeneration = useSyncExternalStore(subscribeConnection, getConnectionGeneration, () => 0);
  const diskLimit = useJson<CacheDiskLimit>('/cache/disk-limit');
  const [limitForm, setLimitForm] = useState<{
    generation: number;
    draft: string | null;
    saving: boolean;
    saveError: string | null;
  }>(() => ({
    generation: connectionGeneration,
    draft: null,
    saving: false,
    saveError: null,
  }));
  const deleteResults = useRef(new Map<string, PrefixCacheDeleteResult>());

  const isCurrentForm = limitForm.generation === connectionGeneration;
  const draft = isCurrentForm ? limitForm.draft : null;
  const saving = isCurrentForm ? limitForm.saving : false;
  const saveError = isCurrentForm ? limitForm.saveError : null;

  const saved = diskLimit.data?.cacheDisk;
  const inputValue = draft ?? saved ?? '';
  const dirty = draft !== null && (saved !== undefined ? draft.trim() !== saved : draft.trim().length > 0);

  const handleSaveLimit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (!dirty || saving) return;
    const targetGeneration = connectionGeneration;
    if (getConnectionGeneration() !== targetGeneration) return;
    setLimitForm((current) => ({
      generation: targetGeneration,
      draft: current.generation === targetGeneration ? current.draft : draft,
      saving: true,
      saveError: null,
    }));
    try {
      const updated = await mutate<CacheDiskLimit>('PUT', '/cache/disk-limit', { cacheDisk: inputValue });
      if (getConnectionGeneration() !== targetGeneration) return;
      diskLimit.patch(() => updated);
      setLimitForm((current) =>
        current.generation === targetGeneration
          ? { generation: targetGeneration, draft: null, saving: false, saveError: null }
          : current,
      );
      toast.success('Saved cache disk limit', {
        description: `Applies on the next engine start (${updated.cacheDisk}).`,
      });
    } catch (err) {
      if (getConnectionGeneration() !== targetGeneration) return;
      setLimitForm((current) =>
        current.generation === targetGeneration ? { ...current, saving: false, saveError: errMessage(err) } : current,
      );
    } finally {
      if (getConnectionGeneration() === targetGeneration) {
        setLimitForm((current) =>
          current.generation === targetGeneration && current.saving ? { ...current, saving: false } : current,
        );
      }
    }
  };

  return (
    <Panel className="col-span-12 @md:col-span-5" title="Manage cache">
      <div className="grid min-w-0 gap-3">
        {showLimit ? (
          <div className="grid min-w-0 gap-2.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="text-body text-secondary">
                Saved limit:{' '}
                <span className="font-mono font-medium text-foreground">
                  {saved ?? (diskLimit.loading ? '…' : '—')}
                </span>
              </span>
              <Link to="/engine" className="link text-caption">
                Open Engine
              </Link>
            </div>
            {diskLimit.data?.problem != null ? (
              <Alert tone="warning" title="Saved limit fell back to auto">
                {diskLimit.data.problem}
              </Alert>
            ) : null}
            {diskLimit.error !== undefined && diskLimit.data === undefined ? (
              <Alert tone="warning" title="Could not read saved limit">
                {diskLimit.error.message}
              </Alert>
            ) : null}
            <form className="grid min-w-0 gap-2.5" onSubmit={(event) => void handleSaveLimit(event)}>
              <Input
                label="Limit for the next engine start"
                value={inputValue}
                placeholder="auto, 0, or 100G"
                description="Applies when the inference engine next starts (auto, 0 for off, or a size such as 100G)."
                error={saveError ?? undefined}
                disabled={diskLimit.loading || saving}
                onChange={(event) => {
                  const value = event.target.value;
                  setLimitForm((current) => ({
                    generation: connectionGeneration,
                    draft: value,
                    saving: current.generation === connectionGeneration ? current.saving : false,
                    saveError: null,
                  }));
                }}
              />
              <div className="flex flex-wrap items-center gap-2">
                <Button type="submit" variant="primary" size="sm" loading={saving} disabled={!dirty || saving}>
                  Save limit
                </Button>
                {dirty ? (
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    disabled={saving}
                    onClick={() => {
                      setLimitForm((current) => ({
                        generation: connectionGeneration,
                        draft: null,
                        saving: current.generation === connectionGeneration ? current.saving : false,
                        saveError: null,
                      }));
                    }}
                  >
                    Discard
                  </Button>
                ) : null}
              </div>
            </form>
          </div>
        ) : null}

        {selectedState !== null ? (
          <>
            <Rule />
            <div className="grid min-w-0 gap-2.5">
              <p className="text-body text-secondary">{lockStatusNote(selectedState, canLock)}</p>
              <div className="flex flex-wrap items-center gap-2">
                <ConfirmPopover
                  key={stateCacheDeleteKey(selectedState)}
                  trigger={{ kind: 'button', label: 'Delete cache', variant: 'danger', size: 'sm' }}
                  align="start"
                  disabled={!selectedState.deletable}
                  disabledReason={deleteDisabledReason(selectedState, canLock)}
                  {...stateCacheDeleteContent(selectedState, deleteResults.current, {
                    onDeleted,
                    onReloadPrefix,
                  })}
                />
              </div>
            </div>
          </>
        ) : null}

        {showFullPaged ? (
          <>
            {showLimit ? <Rule /> : null}
            <div className="grid min-w-0 gap-3">
              <div className="grid gap-1">
                {scopeId === 'all' ? (
                  <span className="text-body font-medium text-foreground">Shared paged cache</span>
                ) : null}
                <p className="text-body text-secondary">
                  Removes prefix blocks and state sidecars from disk. They are made again on demand; the next matching
                  prompt pays full prefill once.
                </p>
              </div>
              <div className="grid justify-items-start gap-1.5">
                <span className="text-body text-secondary">Evict objects older than</span>
                <SegmentedControl
                  label="Eviction age threshold"
                  options={EVICT_OPTIONS}
                  value={String(evictDays)}
                  onValueChange={(value) => {
                    const days = evictDaysOf(value);
                    if (days !== null) onEvictDaysChange(days);
                  }}
                />
              </div>
              <p className="text-body tabular-nums">
                <SwapText text={loading ? '' : evictPreviewText} granularity="char" />
              </p>
              <p className="sr-only" aria-live="polite">
                {announced}
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <ConfirmPopover
                  trigger={{ kind: 'button', label: 'Evict older', variant: 'secondary' }}
                  align="start"
                  disabled={evictDisabled}
                  disabledReason={evictPreviewText}
                  {...evictContent}
                />
              </div>
              <Rule />
              <div className="flex flex-wrap items-center gap-2">
                <ConfirmPopover
                  trigger={{ kind: 'button', label: 'Clear all', variant: 'danger' }}
                  align="start"
                  disabled={clearDisabled}
                  disabledReason={pagedObjects === 0 ? 'Shared paged cache is empty.' : undefined}
                  {...clearContent}
                />
                {!loading && pagedObjects === 0 ? (
                  <span className="text-body text-secondary">Shared paged cache is empty.</span>
                ) : null}
              </div>
            </div>
          </>
        ) : showEmptyPagedLine ? (
          <>
            <Rule />
            <p className="text-body text-secondary">Shared paged cache is empty.</p>
          </>
        ) : null}
      </div>
    </Panel>
  );
}
