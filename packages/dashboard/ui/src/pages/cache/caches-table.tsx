import { Trash2 } from 'lucide-react';
import { useRef, type ReactElement } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { DataTable, type DataColumn } from '../../components/arc-x/data-table/data-table';
import { MiddleText } from '../../components/arc-x/middle-text/middle-text';
import { ModelBadge } from '../../components/arc-x/model-badge/model-badge';
import { NumberValue } from '../../components/arc-x/number-value/number-value';
import { Panel } from '../../components/arc-x/panel/panel';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Alert } from '../../components/arc/alert/alert';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import type {
  CacheInventory,
  CacheScopeId,
  PagedCacheEntry,
  StateCacheEntry,
  UnifiedCacheEntry,
} from '../../lib/cache-view';
import { formatBytes, formatClock, formatCount, formatNumber, formatRelativeTime } from '../../lib/format';
import { lockWord } from '../../lib/prefix-cache';
import type { PrefixCacheDeleteResult } from '../../lib/types';
import styles from './caches-table.module.css';
import { deleteDisabledReason, stateCacheDeleteContent, stateCacheDeleteKey } from './state-cache-delete';

export interface CachesTableProps {
  inventory: CacheInventory;
  scopeId: CacheScopeId;
  loading: boolean;
  prefixError: Error | undefined;
  prefixReceivedAt: number | null;
  onRetryPrefix: () => void;
  onShowAll: () => void;
  onDeleted: (parentRoot: string, namespace: string) => void;
}

/** What the name and state cells read of an entry. */
export type CacheLabel =
  | Pick<StateCacheEntry, 'kind' | 'model' | 'namespace' | 'label' | 'engineNote' | 'lock'>
  | Pick<PagedCacheEntry, 'kind' | 'label' | 'engineNote' | 'active'>;

export function StateBadge({ entry }: { entry: CacheLabel }): ReactElement {
  if (entry.kind === 'paged') {
    if (entry.active) {
      return (
        <Badge size="sm" tone="success">
          Active
        </Badge>
      );
    }
    return <Badge size="sm">Empty</Badge>;
  }
  if (entry.lock === 'held') {
    return (
      <Badge size="sm" tone="success" dot>
        {lockWord(entry.lock)}
      </Badge>
    );
  }
  return (
    <Badge size="sm" outline={entry.lock === 'unknown'}>
      {lockWord(entry.lock)}
    </Badge>
  );
}

export function CacheNameCell({ entry, selected }: { entry: CacheLabel; selected: boolean }): ReactElement {
  return (
    <span className="flex min-w-0 items-center gap-1.5">
      {entry.kind === 'state' && entry.model === null ? (
        <MiddleText text={entry.namespace} className="font-mono" />
      ) : entry.kind === 'state' && entry.model !== null ? (
        <ModelBadge name={entry.model} size="sm" fit="width" />
      ) : (
        <MiddleText text={entry.label} />
      )}
      {entry.kind === 'state' && entry.model !== null ? (
        <span className="shrink-0 font-mono text-caption text-secondary" title={entry.namespace}>
          {entry.namespace.slice(0, 8)}
        </span>
      ) : null}
      {selected ? (
        <Badge size="sm" tone="info" className="shrink-0">
          Selected
        </Badge>
      ) : null}
      {entry.engineNote !== null ? (
        <span className="shrink-0 text-caption text-secondary">{entry.engineNote}</span>
      ) : null}
    </span>
  );
}

export function CachesTable(props: CachesTableProps): ReactElement {
  const { inventory, scopeId, loading, prefixError, prefixReceivedAt, onRetryPrefix, onShowAll, onDeleted } = props;
  const results = useRef(new Map<string, PrefixCacheDeleteResult>());

  const columns: DataColumn<UnifiedCacheEntry>[] = [
    {
      id: 'cache',
      header: 'Cache',
      flex: true,
      truncate: true,
      minWidth: 160,
      sortValue: (entry) => entry.label,
      cell: (entry) => <CacheNameCell entry={entry} selected={entry.id === scopeId} />,
    },
    {
      id: 'type',
      header: 'Type',
      width: 96,
      sortValue: (entry) => (entry.kind === 'state' ? 0 : 1),
      cell: (entry) => <span className="text-secondary">{entry.kind === 'state' ? 'Model state' : 'Paged'}</span>,
    },
    {
      id: 'state',
      header: 'State',
      width: 92,
      sortValue: (entry) => {
        if (entry.kind === 'state') return entry.lock === 'held' ? 0 : entry.lock === 'free' ? 2 : 4;
        return entry.active ? 1 : 3;
      },
      cell: (entry) => <StateBadge entry={entry} />,
    },
    {
      id: 'size',
      header: 'Size',
      align: 'end',
      width: 96,
      sortValue: (entry) => entry.bytes,
      cell: (entry) => (
        <span
          title={
            entry.kind === 'state'
              ? !entry.complete
                ? entry.readError !== null
                  ? `Could not read cache folder (${entry.readError})`
                  : 'Still counting'
                : entry.measuredAtMs !== null
                  ? `as of ${formatClock(entry.measuredAtMs)}`
                  : undefined
              : undefined
          }
        >
          {entry.complete ? '' : '≥ '}
          <NumberValue text={formatBytes(entry.bytes)} countUp={false} />
        </span>
      ),
    },
    {
      id: 'objects',
      header: 'Objects',
      align: 'end',
      width: 80,
      sortValue: (entry) => entry.objects,
      cell: (entry) => formatCount(entry.objects),
    },
    {
      id: 'lookups',
      header: 'Lookups',
      align: 'end',
      width: 84,
      minTableWidth: 640,
      headerTitle: 'Lookups in the last 30 days',
      sortValue: (entry) => entry.totals.hits + entry.totals.misses,
      cell: (entry) => {
        const count = entry.totals.hits + entry.totals.misses;
        return count > 0 ? formatCount(count) : '—';
      },
    },
    {
      id: 'lastUsed',
      header: 'Last used',
      width: 112,
      minTableWidth: 560,
      sortValue: (entry) =>
        entry.kind === 'state' && entry.lock === 'held' ? Number.MAX_SAFE_INTEGER : entry.lastUsedMs,
      cell: (entry) => {
        if (entry.kind === 'state' && entry.lock === 'held') return 'in use now';
        if (entry.lastUsedMs === null) return '—';
        return <span title={new Date(entry.lastUsedMs).toISOString()}>{formatRelativeTime(entry.lastUsedMs)}</span>;
      },
    },
    {
      id: 'actions',
      header: '',
      align: 'end',
      width: 96,
      cell: (entry) => (
        <span
          className="inline-flex items-center justify-end gap-0.5"
          onClick={(event) => {
            event.stopPropagation();
          }}
        >
          <CopyButton
            value={entry.root}
            iconOnly
            variant="plain"
            label={entry.kind === 'paged' ? 'Copy paged cache folder' : 'Copy cache folder'}
          />
          {entry.kind === 'state' ? (
            <ConfirmPopover
              key={stateCacheDeleteKey(entry)}
              trigger={{
                kind: 'icon',
                label: `Delete cache ${entry.namespace.slice(0, 8)}…`,
                icon: <Trash2 size={16} strokeWidth={1.75} aria-hidden="true" />,
                size: 'sm',
              }}
              align="end"
              disabled={!entry.deletable}
              disabledReason={deleteDisabledReason(entry, inventory.canLock)}
              {...stateCacheDeleteContent(entry, results.current, {
                onDeleted,
                onReloadPrefix: onRetryPrefix,
              })}
            />
          ) : null}
        </span>
      ),
    },
  ];

  const hasAlerts = prefixError !== undefined || inventory.prefixErrors.length > 0;
  const footer = inventory.truncated
    ? `Showing ${formatNumber(inventory.stateEntries.length)} model caches. More exist in this folder.`
    : inventory.counting
      ? 'Counting model cache files…'
      : undefined;

  return (
    <Panel
      title="Caches"
      padding="none"
      actions={
        inventory.volume !== null || scopeId !== 'all' ? (
          <span className="flex flex-wrap items-center gap-2">
            {inventory.volume !== null ? (
              <span className="text-caption text-secondary tabular-nums">
                {`${formatBytes(inventory.volume.availableBytes)} free of ${formatBytes(inventory.volume.sizeBytes)}`}
              </span>
            ) : null}
            {scopeId !== 'all' ? (
              <Button type="button" variant="secondary" size="sm" onClick={onShowAll}>
                Show all
              </Button>
            ) : null}
          </span>
        ) : undefined
      }
    >
      <div className="grid min-w-0 gap-3">
        {hasAlerts ? (
          <div className="grid gap-2 px-4">
            {prefixError !== undefined ? (
              <Alert
                tone="warning"
                title={prefixReceivedAt === null ? 'Could not load model caches' : 'Could not refresh model caches'}
              >
                <span className="grid justify-items-start gap-2">
                  <span>
                    {prefixReceivedAt === null
                      ? prefixError.message
                      : `Showing data from ${formatClock(prefixReceivedAt)}.`}
                  </span>
                  <Button type="button" variant="secondary" size="sm" onClick={onRetryPrefix}>
                    Try again
                  </Button>
                </span>
              </Alert>
            ) : null}
            {inventory.prefixErrors.map((err) => (
              <Alert key={err.root} tone="warning" title="Could not read model caches folder">
                <span>
                  <PathText path={err.root} />
                  {`: ${err.code === 'ENOTDIR' ? 'It is not a folder' : `The system answered ${err.code}`}. Its caches, if any, are not listed.`}
                </span>
              </Alert>
            ))}
          </div>
        ) : null}
        <DataTable
          caption="Caches"
          density="compact"
          className={styles.table}
          columns={columns}
          rows={inventory.entries}
          rowKey={(entry) => entry.id}
          rowTo={(entry) => (entry.id === scopeId ? '/cache' : `/cache?cache=${encodeURIComponent(entry.id)}`)}
          rowAttrs={(entry) => ({
            'data-cache-id': entry.id,
            ...(entry.kind === 'state' ? { 'data-namespace': entry.namespace, 'data-lock': entry.lock } : {}),
            ...(entry.id === scopeId ? { 'data-selected': 'true' } : {}),
          })}
          defaultSort={{ id: 'size', direction: 'desc' }}
          loading={loading}
          loadingRows={3}
          empty={{
            title: 'No caches yet',
            description: 'Disk caches appear here once a model runs with persistence enabled.',
          }}
          footer={footer}
        />
      </div>
    </Panel>
  );
}
