import { RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react';
import { useSearchParams } from 'react-router-dom';

import { ChartCard, type ChartState } from '../components/arc-x/chart-card/chart-card';
import type { ChartPoint, ChartSeries } from '../components/arc-x/chart/types';
import { CompactField } from '../components/arc-x/compact-field/compact-field';
import { ConfirmDialog } from '../components/arc-x/confirm-dialog/confirm-dialog';
import type { ConfirmContent } from '../components/arc-x/confirm-popover/confirm-popover';
import { Disclosure } from '../components/arc-x/disclosure/disclosure';
import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { Panel } from '../components/arc-x/panel/panel';
import { PathText } from '../components/arc-x/path-text/path-text';
import { Placeholder } from '../components/arc-x/placeholder/placeholder';
import { Meter, SplitBar } from '../components/arc-x/split-bar/split-bar';
import { StackedBarChart } from '../components/arc-x/stacked-bar-chart/stacked-bar-chart';
import { HintFacts, StatGroup, StatTile } from '../components/arc-x/stat-tile/stat-tile';
import { TrendChart } from '../components/arc-x/trend-chart/trend-chart';
import { Alert } from '../components/arc/alert/alert';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { CopyButton } from '../components/arc/copy-button/copy-button';
import SegmentedControl, { type Segment } from '../components/arc/segmented-control/segmented-control';
import { Select } from '../components/arc/select/select';
import { mutate } from '../lib/api';
import { buildCacheInventory, resolveCacheScope, selectCacheView, type CacheScopeId } from '../lib/cache-view';
import { evictPreview, hitRateSeries, sidecarReading } from '../lib/cold-tier';
import {
  formatBytes,
  formatBytesParts,
  formatClock,
  formatCount,
  formatCountNoun,
  formatNumber,
  formatPercentValue,
  formatRate,
  formatRelativeTime,
} from '../lib/format';
import { useHeld } from '../lib/held';
import { useDataVersion } from '../lib/live';
import { axisNumber, byteAxis } from '../lib/metrics-view';
import { parseModelDisplay } from '../lib/model-display';
import { STEP_GAP_MS } from '../lib/prefix-cache';
import { alignedRange } from '../lib/range';
import { LOOKUP_SERIES, SERIES_A, SERIES_B } from '../lib/series';
import { bucketPoint } from '../lib/timeseries';
import { toast } from '../lib/toast';
import type { CacheMutationResult, CacheResponse, PrefixCacheResponse } from '../lib/types';
import { LIVE_REFETCH_FAST_MS, reloadMountedQueries, useJson } from '../lib/use-api';
import { useCommands, type AppCommand } from '../shell/commands';
import { Page, PageGrid, PageHeader, PageStack } from '../shell/page';
import { CachesTable } from './cache/caches-table';
import { DiskCacheLine } from './cache/disk-cache-line';
import { ManageCache, type EvictDays } from './cache/manage-cache';

type Pending = { kind: 'clear' } | { kind: 'evict'; days: EvictDays } | null;

/** The page asks again this long after an answer without the recorded turns. */
const TURNS_RETRY_MS = 10_000;
const STATE_SCAN_BASE_DELAY_MS = STEP_GAP_MS;
const STATE_SCAN_MAX_DELAY_MS = 5_000;
const STATE_SCAN_MAX_BACKOFF_EXP = 5;

const MEASURE_OPTIONS: Segment[] = [
  { value: 'objects', label: 'Objects' },
  { value: 'bytes', label: 'Bytes' },
];
const VIEW_OPTIONS: Segment[] = [
  { value: 'lookups', label: 'Lookups' },
  { value: 'rate', label: 'Hit rate' },
];

const KEPT_SERIES: ChartSeries[] = [
  { key: 'kept', label: 'Kept', color: SERIES_A },
  { key: 'evict', label: 'Would be evicted', color: SERIES_A, pattern: 'alt' },
];
const OBJECTS_SERIES: ChartSeries[] = [{ key: 'total', label: 'Objects', color: SERIES_A }];
const BYTES_AGE_SERIES: ChartSeries[] = [{ key: 'total', label: 'Bytes', color: SERIES_A }];
const BYTES_SERIES: ChartSeries[] = [
  { key: 'written', label: 'Written', color: SERIES_A },
  { key: 'restored', label: 'Restored', color: SERIES_B },
];

const HEALTH_HELP =
  'Counters are per turn for the selected cache view. A corruption always costs a miss, so never add the two. ' +
  'A decline is neither a hit nor a miss: a refused restore looks nothing up. Sidecars hold family state kept outside ' +
  'the paged pool; the sidecar figures on the queue tile are a share of the object counts beside them. Writes, ' +
  'evictions and write errors advance on a background thread, so those totals are approximate.';

function plural(n: number, one: string, many: string): string {
  return n === 1 ? one : many;
}

/** The start index of the age histogram an eviction of `days` removes from. */
function evictStart(days: EvictDays): number {
  return days >= 30 ? 3 : days >= 7 ? 2 : 1;
}

function Strong({ children }: { children: ReactNode }): ReactElement {
  return <span className="font-medium text-foreground">{children}</span>;
}

/** A value split into the tile's value and unit; '—' becomes null. */
function bytesTile(bytes: number | null | undefined): { value: string | null; unit?: string } {
  const parts = formatBytesParts(bytes);
  return parts.value === '—' ? { value: null } : { value: parts.value, unit: parts.unit };
}

/** A tile hint that a problem marks with "Check"; the words go under the mark when they do not fit beside it. */
function Alarm({ on, children }: { on: boolean; children: string }): ReactElement {
  return (
    <span className="flex min-w-0 flex-wrap items-center gap-x-1.5">
      {on ? (
        <Badge size="sm" tone="danger" className="shrink-0">
          Check
        </Badge>
      ) : null}
      <span className="min-w-0">
        <HintFacts text={children} />
      </span>
    </span>
  );
}

export default function Cache(): ReactElement {
  const [params, setSearch] = useSearchParams();
  const cache = useJson<CacheResponse>('/cache', { live: { minIntervalMs: LIVE_REFETCH_FAST_MS } });
  const prefix = useJson<PrefixCacheResponse>('/cache/prefix', { live: true });
  const held = useHeld(cache);
  const data = held.data;
  const scope = data?.scope;
  const loading = data === undefined;
  /** Why no number from recorded turns can be shown. */
  const turnsMissing = data?.turnsMissing ?? null;

  const [evictDays, setEvictDays] = useState<EvictDays>(7);
  const [announced, setAnnounced] = useState('');
  const [measure, setMeasure] = useState<'objects' | 'bytes'>('objects');
  const [trendMode, setTrendMode] = useState<'lookups' | 'rate'>('lookups');
  const [pending, setPending] = useState<Pending>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [receivedAt, setReceivedAt] = useState<number | null>(null);
  const [prefixReceivedAt, setPrefixReceivedAt] = useState<number | null>(null);
  const result = useRef<CacheMutationResult | null>(null);
  const scanProgress = useRef<{ data: CacheResponse | null; signature: string | null; stalls: number }>({
    data: null,
    signature: null,
    stalls: 0,
  });
  const reloadCache = cache.reload;

  useEffect(() => {
    if (cache.data === undefined) {
      scanProgress.current = { data: null, signature: null, stalls: 0 };
      return;
    }
    setReceivedAt(Date.now());
    const incompleteTiers = (cache.data.stateTiers ?? []).filter(
      (tier) => tier.disk.complete === false && tier.disk.readError == null,
    );
    if (incompleteTiers.length === 0) {
      scanProgress.current = { data: cache.data, signature: null, stalls: 0 };
      return;
    }
    const signature = incompleteTiers
      .map(
        (tier) =>
          `${tier.root}:${String(tier.disk.totalBytes)}:${String(tier.disk.stateCount + tier.disk.segmentCount + tier.disk.blockCount)}`,
      )
      .sort()
      .join('|');
    let stalls = scanProgress.current.stalls;
    if (scanProgress.current.data !== cache.data) {
      stalls =
        scanProgress.current.signature === signature
          ? Math.min(scanProgress.current.stalls + 1, STATE_SCAN_MAX_BACKOFF_EXP)
          : 0;
      scanProgress.current = { data: cache.data, signature, stalls };
    }
    const delayMs = Math.min(STATE_SCAN_MAX_DELAY_MS, STATE_SCAN_BASE_DELAY_MS * 2 ** stalls);
    const timer = setTimeout(() => {
      reloadCache();
    }, delayMs);
    return () => {
      clearTimeout(timer);
    };
  }, [cache.data, reloadCache]);

  useEffect(() => {
    if (cache.data?.turnsMissing == null) return;
    const timer = setTimeout(reloadCache, TURNS_RETRY_MS);
    return () => clearTimeout(timer);
  }, [cache.data, reloadCache]);

  useEffect(() => {
    if (prefix.data === undefined) return;
    setPrefixReceivedAt(Date.now());
    if (prefix.data.counting) prefix.reload();
  }, [prefix.data]);

  const dataVersion = useDataVersion();
  const range = useMemo(() => alignedRange('30d'), [dataVersion]);
  const now = range.to - 1;

  const inventory = useMemo(
    () => buildCacheInventory(data, prefix.data, range.starts),
    [data, prefix.data, range.starts],
  );

  const rawScope = params.get('cache');
  const scopeId = resolveCacheScope(rawScope, inventory.entries);
  const setScope = useCallback(
    (next: CacheScopeId) => {
      setSearch(
        (current) => {
          const updated = new URLSearchParams(current);
          if (next === 'all') updated.delete('cache');
          else updated.set('cache', next);
          return updated;
        },
        { replace: true },
      );
    },
    [setSearch],
  );

  const view = useMemo(
    () => selectCacheView(scopeId, data, inventory, range.starts),
    [scopeId, data, inventory, range.starts],
  );

  const scopeOptions = useMemo(() => {
    const modelCounts = new Map<string, number>();
    for (const entry of inventory.stateEntries) {
      if (entry.model !== null) modelCounts.set(entry.model, (modelCounts.get(entry.model) ?? 0) + 1);
    }
    const list: Array<{ value: string; label: string }> = [{ value: 'all', label: 'All caches' }];
    for (const entry of inventory.entries) {
      if (entry.kind === 'state') {
        const modelLabel = entry.model !== null ? parseModelDisplay(entry.model).name : entry.label;
        const label =
          entry.model !== null && (modelCounts.get(entry.model) ?? 0) > 1
            ? `${modelLabel} (${entry.namespace.slice(0, 8)})`
            : modelLabel;
        list.push({ value: entry.id, label });
      } else {
        list.push({ value: entry.id, label: entry.label });
      }
    }
    if (scopeId === 'paged' && !list.some((opt) => opt.value === 'paged')) {
      list.push({ value: 'paged', label: 'Shared paged cache' });
    }
    return list;
  }, [inventory, scopeId]);

  const lookups = view.totals.hits + view.totals.misses;
  const declines = view.health.restoreDeclines;
  const sidecar = sidecarReading(view.pagedEntry?.health, scope, view.pagedEntry?.totals.hits ?? 0);
  const sidecarQueueDrops = view.pagedEntry?.health.sidecarQueueDrops ?? 0;

  const pagedEntry = view.pagedEntry;
  const pagedObjects = pagedEntry?.objects ?? 0;
  const pagedBlocks = pagedEntry?.entryCount ?? 0;
  const pagedSidecars = pagedEntry?.sidecarCount ?? 0;
  const pagedTotalBytes = pagedEntry?.bytes ?? 0;

  const previewOf = (days: EvictDays): string => {
    const preview = loading ? { count: 0, bytes: 0 } : evictPreview(view.evictHistogram, days);
    return preview.count === 0
      ? 'Nothing is that old.'
      : `${formatNumber(preview.count)} ${plural(preview.count, 'object', 'objects')} · ${formatBytes(preview.bytes)} would be removed`;
  };
  const evictP = loading ? { count: 0, bytes: 0 } : evictPreview(view.evictHistogram, evictDays);
  const previewText = previewOf(evictDays);
  const evictDisabled = cache.loading || !view.canEvictByAge || evictP.count === 0;
  const clearDisabled = cache.loading || pagedObjects === 0;

  const splitEvict = view.canEvictByAge && scopeId === 'paged';

  const ageChart = useMemo(() => {
    const buckets = view.ageHistogram;
    const start = evictStart(evictDays);
    const axis = byteAxis(Math.max(0, ...buckets.map((bucket) => bucket.bytes)));
    let objects = 0;
    let bytes = 0;
    const points: ChartPoint[] = buckets.map((bucket, index): ChartPoint => {
      objects += bucket.count;
      bytes += bucket.bytes;
      const value = measure === 'objects' ? bucket.count : bucket.bytes / axis.div;
      const label = `${bucket.label} · ${formatNumber(bucket.count)} ${plural(bucket.count, 'object', 'objects')} · ${formatBytes(bucket.bytes)}`;
      if (splitEvict) {
        const evicted = index >= start;
        return {
          key: bucket.label,
          label,
          axisLabel: bucket.label,
          values: { kept: evicted ? 0 : value, evict: evicted ? value : 0 },
        };
      }
      return {
        key: bucket.label,
        label,
        axisLabel: bucket.label,
        values: { total: value },
      };
    });
    return { data: points, unit: measure === 'objects' ? 'objects' : axis.unit, objects, bytes };
  }, [view.ageHistogram, evictDays, measure, splitEvict]);

  const lookupChart = useMemo(() => {
    const days = hitRateSeries(view.trend, range.starts);
    const lookupData: ChartPoint[] = days.map((day) => {
      const point = bucketPoint(day.t, 'day', now);
      const rate = formatRate(day.hits, day.lookups);
      return {
        ...point,
        label: day.lookups > 0 ? `${point.label} · hit rate ${rate}` : point.label,
        values: { hits: day.hits, misses: day.lookups - day.hits },
      };
    });
    const rateData: ChartPoint[] = days.map((day) => ({
      ...bucketPoint(day.t, 'day', now),
      values: { rate: day.rate },
      samples: { rate: day.lookups },
    }));
    const inWindow = days.reduce((sum, day) => sum + day.lookups, 0);
    return { lookupData, rateData, inWindow };
  }, [view.trend, range.starts, now]);

  const bytesChart = useMemo(() => {
    const byDay = new Map<number, { written: number; restored: number }>();
    for (const row of view.trend) {
      const seen = byDay.get(row.t);
      byDay.set(row.t, {
        written: (seen?.written ?? 0) + row.bytesWritten,
        restored: (seen?.restored ?? 0) + row.bytesRestored,
      });
    }
    let max = 0;
    let written = 0;
    let restored = 0;
    for (const t of range.starts) {
      const day = byDay.get(t);
      max = Math.max(max, day?.written ?? 0, day?.restored ?? 0);
      written += day?.written ?? 0;
      restored += day?.restored ?? 0;
    }
    const axis = byteAxis(max);
    const points: ChartPoint[] = range.starts.map((t) => {
      const day = byDay.get(t);
      return {
        ...bucketPoint(t, 'day', now),
        values: { written: (day?.written ?? 0) / axis.div, restored: (day?.restored ?? 0) / axis.div },
      };
    });
    return { data: points, unit: axis.unit, written, restored };
  }, [view.trend, range.starts, now]);

  const chartState = (empty: boolean): ChartState =>
    loading ? 'loading' : empty ? 'empty' : held.held ? 'held' : 'ready';

  const toastResult = (title: string): void => {
    const done = result.current;
    toast.success(title, {
      description:
        done === null
          ? undefined
          : `${formatNumber(done.removed)} ${plural(done.removed, 'object', 'objects')} removed · ${formatBytes(done.freedBytes)} freed`,
    });
  };

  const evictContent = (days: EvictDays): ConfirmContent => {
    const preview = loading ? { count: 0, bytes: 0 } : evictPreview(view.evictHistogram, days);
    const daysText = `${String(days)} ${plural(days, 'day', 'days')}`;
    return {
      title: 'Evict old cache objects?',
      description: (
        <>
          Removes shared paged cache objects (prefix blocks and state sidecars) older than <Strong>{daysText}</Strong>.
          This frees an estimated{' '}
          <Strong>
            {`${formatNumber(preview.count)} ${plural(preview.count, 'object', 'objects')} · ${formatBytes(preview.bytes)}`}
          </Strong>
          . Newer objects are kept.
        </>
      ),
      confirmLabel: 'Evict',
      workingLabel: 'Evicting…',
      successLabel: 'Evicted',
      tone: 'neutral',
      errorTitle: 'Failed to update cache',
      onConfirm: async () => {
        result.current = await mutate<CacheMutationResult>('DELETE', '/cache', { olderThanDays: days });
      },
      onDone: () => {
        cache.reload();
        toastResult(`Evicted paged cache objects older than ${daysText}`);
      },
    };
  };

  const clearContent: ConfirmContent = {
    title: 'Clear the shared paged cache?',
    description: (
      <>
        Removes all <Strong>{`${formatNumber(pagedObjects)} ${plural(pagedObjects, 'object', 'objects')}`}</Strong> (
        {`${formatNumber(pagedBlocks)} prefix ${plural(pagedBlocks, 'block', 'blocks')} and ${formatNumber(pagedSidecars)} state ${plural(pagedSidecars, 'sidecar', 'sidecars')}, ${formatBytes(pagedTotalBytes)} in total`}
        ) from the shared paged cache. This cannot be undone.
      </>
    ),
    confirmLabel: 'Clear all',
    workingLabel: 'Clearing…',
    successLabel: 'Cleared',
    tone: 'danger',
    errorTitle: 'Failed to update cache',
    onConfirm: async () => {
      result.current = await mutate<CacheMutationResult>('DELETE', '/cache', { all: true });
    },
    onDone: () => {
      cache.reload();
      toastResult('Cleared shared paged cache');
    },
  };

  const handleStateDeleted = useCallback(
    (parentRoot: string, namespace: string) => {
      prefix.patch((current) => ({
        ...current,
        roots: current.roots.map((root) =>
          root.root === parentRoot
            ? { ...root, namespaces: root.namespaces.filter((ns) => ns.namespace !== namespace) }
            : root,
        ),
      }));
      cache.reload();
      if (
        view.selectedEntry?.kind === 'state' &&
        view.selectedEntry.namespace === namespace &&
        view.selectedEntry.parentRoot === parentRoot
      ) {
        setScope('all');
      }
    },
    [prefix, cache, view.selectedEntry, setScope],
  );

  const commands = useMemo((): AppCommand[] => {
    const list: AppCommand[] = [
      {
        id: 'cache-scope-all',
        label: 'Cache: show all caches',
        group: 'Cache',
        run: () => setScope('all'),
      },
    ];
    for (const entry of inventory.entries) {
      const entryLabel =
        entry.kind === 'state' && entry.model !== null ? parseModelDisplay(entry.model).name : entry.label;
      list.push({
        id: `cache-scope-${entry.id}`,
        label: `Cache: show ${entryLabel}`,
        group: 'Cache',
        run: () => setScope(entry.id),
      });
    }
    if (!evictDisabled) {
      list.push({
        id: 'cache-evict',
        label: 'Evict old cache objects…',
        group: 'Cache',
        run: () => setPending({ kind: 'evict', days: evictDays }),
      });
    }
    if (!clearDisabled) {
      list.push({
        id: 'cache-clear',
        label: 'Clear shared paged cache…',
        group: 'Cache',
        run: () => setPending({ kind: 'clear' }),
      });
    }
    return list;
  }, [inventory.entries, evictDisabled, clearDisabled, evictDays, setScope]);
  useCommands(commands);

  const refresh = async (): Promise<void> => {
    setRefreshing(true);
    try {
      await mutate('POST', '/ingest');
    } catch {
      // A failed ingest still leaves the last index to read.
    } finally {
      reloadMountedQueries();
      setRefreshing(false);
    }
  };

  const header = (
    <PageHeader
      sticky
      title="Cache"
      description={
        <>
          <span className="block">Disk caches: use, reuse and health.</span>
          {view.path === null ? null : (
            <span className="mt-1 flex min-w-0 items-center gap-1">
              <span className="min-w-0 truncate text-caption text-secondary">
                <PathText path={view.path} title={view.canonicalPath ?? view.path} />
                {view.exists ? '' : ' · not created yet'}
              </span>
              <CopyButton value={view.path} iconOnly variant="plain" label="Copy cache path" />
            </span>
          )}
        </>
      }
      controls={
        <CompactField>
          <Select
            label="Cache"
            menuWidth="content"
            options={scopeOptions}
            value={scopeId}
            onValueChange={(value) => setScope(value as CacheScopeId)}
          />
        </CompactField>
      }
      actions={
        <IconButton
          label="Refresh data"
          variant="secondary"
          icon={<RefreshCw size={16} aria-hidden="true" />}
          loading={refreshing}
          onClick={() => void refresh()}
        />
      }
    />
  );

  if (cache.error !== undefined && data === undefined) {
    return (
      <Page>
        {header}
        <Alert tone="danger" title="Could not load the cache">
          <span className="grid justify-items-start gap-2">
            <span>{cache.error.message}</span>
            <Button variant="secondary" size="sm" onClick={cache.reload}>
              Try again
            </Button>
          </span>
        </Alert>
      </Page>
    );
  }

  const scopeWord = scopeId === 'all' ? 'all caches' : 'this cache only';
  const hitHint =
    turnsMissing !== null
      ? 'not known now'
      : lookups > 0
        ? `${formatCountNoun(view.totals.hits, 'hit', 'hits', formatCount)} · ${formatCountNoun(view.totals.misses, 'miss', 'misses', formatCount)}`
        : declines > 0
          ? `${formatCount(declines)} ${plural(declines, 'restore', 'restores')} refused · no lookup was performed`
          : scopeId === 'all'
            ? 'no lookups recorded'
            : 'no lookups recorded for this cache';

  const restoreFamilies = data?.restoreFamilies ?? [];
  const ageEmptyHint = scopeId.startsWith('state:')
    ? 'State files and KV segments appear here as this model persists prefixes to disk.'
    : restoreFamilies.length > 0
      ? `Objects appear when a persistent paged cache is used by a restore-eligible family: ${restoreFamilies.join(', ')}.`
      : 'Objects appear when a persistent paged cache is used by a restore-eligible model family.';

  const ageSubtitle =
    scopeId === 'paged'
      ? `Prefix blocks and state sidecars · ${ageChart.unit}`
      : scopeId.startsWith('state:')
        ? `State files and KV segments · ${ageChart.unit}`
        : inventory.stateEntries.length > 0
          ? `All disk cache objects · ${ageChart.unit}`
          : `Prefix blocks and state sidecars · ${ageChart.unit}`;

  const trendEmptyHint =
    scopeId === 'paged' && view.modelStateLookups > 0
      ? `Model state caches recorded ${formatCountNoun(view.modelStateLookups, 'lookup', 'lookups', formatCount)} in the last ${String(scope?.trendWindowDays ?? 30)} days.`
      : view.excludedLookups > 0
        ? `${formatCountNoun(view.excludedLookups, 'lookup was', 'lookups were')} recorded against a different or unattributed cache root (see the note above).`
        : (scope?.disabledTurns ?? 0) > 0
          ? `${formatNumber(scope?.disabledTurns ?? 0)} ${plural(scope?.disabledTurns ?? 0, 'turn', 'turns')} ran with the disk cache off, so nothing was looked up.`
          : scopeId.startsWith('state:')
            ? 'Lookups are recorded per turn when this model runs with its persistent state cache.'
            : 'Lookups are recorded per turn when a model runs with a persistent disk cache.';

  const trendEmptyAction =
    scopeId === 'paged' && view.modelStateLookups > 0 ? (
      <Button type="button" variant="secondary" size="sm" onClick={() => setScope('all')}>
        Show all caches
      </Button>
    ) : undefined;

  const corruptionsSeen = view.health.corruptions > 0 || view.health.corruptionsTotal > 0;
  const writeErrorsSeen = view.health.writeErrors > 0 || view.health.writeErrorsTotal > 0;
  const capturesHint =
    sidecar.captures === 0
      ? sidecar.unrooted > 0
        ? `${formatNumber(sidecar.unrooted)} ran with no cache attached (persistence off, or the cache never opened)`
        : 'not reached (dense families keep no state outside the pool)'
      : sidecar.stranded
        ? 'nothing written and nothing on disk: no prefix can restore state'
        : `${formatNumber(sidecar.written)} written · ${formatNumber(sidecar.persisted)} already on disk · ${formatNumber(sidecar.noAnchor)} found no anchor`;
  const installsHint = sidecar.replayed
    ? 'state was on disk and prefixes restored: every one re-derived by a full replay'
    : sidecar.installed > 0
      ? 'restored prefixes that reused family state instead of replaying it'
      : 'no restored prefix carried family state in this window';

  const showSidecarTiles = loading ? scopeId === 'all' || scopeId === 'paged' : view.showSidecarHealth;
  const usage = bytesTile(loading ? undefined : view.totalBytes);
  const restored = bytesTile(loading ? undefined : view.totals.bytesRestored);
  const hitRate = formatRate(view.totals.hits, lookups);
  const oldest = view.oldestMtime;
  const windowDays = String(scope?.trendWindowDays ?? 30);

  return (
    <Page busy={cache.loading || cache.refreshing}>
      {header}
      <DiskCacheLine scope={turnsMissing === null ? scope : undefined} />
      {cache.error !== undefined ? (
        <Alert tone="warning" title="Could not refresh">
          <span className="grid justify-items-start gap-2">
            <span>{`Showing data from ${formatClock(receivedAt)}.`}</span>
            <Button variant="secondary" size="sm" onClick={cache.reload}>
              Try again
            </Button>
          </span>
        </Alert>
      ) : null}
      {turnsMissing !== null ? (
        <Alert tone="warning" title="Numbers from recorded turns are missing">
          <span className="grid">
            <span>{turnsMissing}</span>
            <span>The disk numbers below are complete.</span>
          </span>
        </Alert>
      ) : null}
      {view.excludedNotes.length > 0 ? (
        <Alert tone="info" title="Some turns are not counted here">
          {view.excludedNotes.join(' ')}
        </Alert>
      ) : null}

      <PageStack>
        <StatGroup label="Disk cache">
          <StatTile
            label="Usage"
            value={usage.value}
            unit={usage.unit}
            loading={loading}
            held={held.held}
            hint={view.usageHint}
            footer={
              view.quotaBytes > 0 ? (
                <Meter
                  size="thin"
                  label={`${
                    view.selectedEntry?.kind === 'state' && view.selectedEntry.model !== null
                      ? parseModelDisplay(view.selectedEntry.model).name
                      : view.label
                  } using ${formatBytes(view.totalBytes)} of ${formatBytes(view.quotaBytes)} quota`}
                  value={view.totalBytes}
                  max={view.quotaBytes}
                />
              ) : loading && scopeId === 'paged' ? (
                <Placeholder height={6} radius="pill" />
              ) : undefined
            }
          />
          <StatTile
            label="Objects"
            value={loading ? null : formatCount(view.objects)}
            loading={loading}
            held={held.held}
            hint={view.objectsHint}
          />
          <StatTile
            label="Hit rate"
            value={hitRate === '—' ? null : hitRate}
            loading={loading}
            held={held.held}
            hint={hitHint}
          />
          <StatTile
            label="Bytes restored"
            value={turnsMissing === null ? restored.value : null}
            unit={turnsMissing === null ? restored.unit : undefined}
            loading={loading}
            held={held.held}
            hint={turnsMissing === null ? `${formatBytes(view.totals.bytesWritten)} landed` : 'not known now'}
          />
          <StatTile
            label="Oldest object"
            value={oldest === null ? null : formatRelativeTime(oldest)}
            loading={loading}
            held={held.held}
            hint={view.newestMtime != null ? `newest ${formatRelativeTime(view.newestMtime)}` : 'empty cache'}
          />
        </StatGroup>

        <CachesTable
          inventory={inventory}
          scopeId={scopeId}
          loading={loading && prefix.loading}
          prefixError={prefix.error}
          prefixReceivedAt={prefixReceivedAt}
          onRetryPrefix={prefix.reload}
          onShowAll={() => setScope('all')}
          onDeleted={handleStateDeleted}
        />

        <PageGrid>
          <ChartCard
            className="col-span-12 @md:col-span-7"
            title="Objects by age"
            height={200}
            subtitle={ageSubtitle}
            state={chartState(ageChart.objects === 0)}
            empty={
              view.ageDataStatus === 'unavailable' && view.objects > 0
                ? {
                    title: 'Age breakdown unavailable.',
                    hint:
                      view.selectedEntry?.kind === 'state' && view.selectedEntry.readError !== null
                        ? `Could not read this cache folder to measure file ages (${view.selectedEntry.readError}).`
                        : 'This host does not report per-file age data for model state caches.',
                  }
                : {
                    title: scopeId.startsWith('state:')
                      ? 'No objects in this cache yet.'
                      : 'No cached objects persisted yet.',
                    hint: ageEmptyHint,
                  }
            }
            actions={
              <SegmentedControl
                label="Measure"
                options={MEASURE_OPTIONS}
                value={measure}
                onValueChange={(value) => {
                  if (value === 'objects' || value === 'bytes') setMeasure(value);
                }}
              />
            }
            footnote={`${formatCountNoun(ageChart.objects, 'object', 'objects')} · ${formatBytes(ageChart.bytes)}${view.ageDataStatus === 'partial' ? ' · excludes caches without age data' : ''}`}
          >
            <StackedBarChart
              label="Objects by age"
              unit={ageChart.unit}
              data={ageChart.data}
              series={splitEvict ? KEPT_SERIES : measure === 'objects' ? OBJECTS_SERIES : BYTES_AGE_SERIES}
              formatValue={measure === 'objects' ? formatNumber : undefined}
              formatTick={measure === 'objects' ? formatCount : undefined}
            />
          </ChartCard>

          <ManageCache
            scopeId={scopeId}
            selectedEntry={view.selectedEntry}
            pagedObjects={pagedObjects}
            canLock={inventory.canLock}
            loading={loading}
            evictDays={evictDays}
            evictPreviewText={previewText}
            announced={announced}
            evictDisabled={evictDisabled}
            clearDisabled={clearDisabled}
            evictContent={evictContent(evictDays)}
            clearContent={clearContent}
            onEvictDaysChange={(days) => {
              setEvictDays(days);
              if (!loading) setAnnounced(previewOf(days));
            }}
            onDeleted={handleStateDeleted}
            onReloadPrefix={prefix.reload}
          />

          {turnsMissing === null ? (
            <>
              <ChartCard
                className="col-span-12 @md:col-span-7"
                title="Cache hit / miss trend"
                height={200}
                subtitle={
                  trendMode === 'lookups'
                    ? scopeId === 'all'
                      ? `Lookups across all disk caches, per day · last ${windowDays} days`
                      : `Lookups against this cache, per day · last ${windowDays} days`
                    : 'Hits ÷ lookups per day · % · axis does not start at 0'
                }
                state={chartState(lookupChart.inWindow === 0)}
                empty={{
                  title:
                    scopeId === 'all'
                      ? 'No hits or misses recorded yet.'
                      : 'No hits or misses recorded for this cache.',
                  hint: trendEmptyHint,
                  action: trendEmptyAction,
                }}
                actions={
                  <SegmentedControl
                    label="View"
                    options={VIEW_OPTIONS}
                    value={trendMode}
                    onValueChange={(value) => {
                      if (value === 'lookups' || value === 'rate') setTrendMode(value);
                    }}
                  />
                }
                footnote={`${formatCountNoun(view.totals.hits, 'hit', 'hits', formatCount)} · ${formatCountNoun(view.totals.misses, 'miss', 'misses', formatCount)} · ${scopeWord}`}
              >
                {trendMode === 'lookups' ? (
                  <StackedBarChart
                    label="Cache hit / miss trend"
                    unit="lookups"
                    data={lookupChart.lookupData}
                    series={LOOKUP_SERIES}
                    formatValue={formatNumber}
                    formatTick={formatCount}
                  />
                ) : (
                  <TrendChart
                    label="Cache hit rate per day"
                    unit="%"
                    yMin="auto"
                    lowSampleBelow={5}
                    data={lookupChart.rateData}
                    series={[{ key: 'rate', label: 'Hit rate', color: 'var(--series-1)' }]}
                    formatValue={(value) => formatPercentValue(value / 100)}
                    formatTick={axisNumber}
                  />
                )}
              </ChartCard>

              <ChartCard
                className="col-span-12 @md:col-span-5"
                title="Bytes written and restored"
                height={200}
                subtitle={`Per day · ${bytesChart.unit}`}
                state={chartState(bytesChart.written + bytesChart.restored === 0)}
                empty={{
                  title: 'Nothing written or restored yet',
                  hint: 'Bytes move when a prompt prefix is saved to disk or read back.',
                }}
                footnote={`${formatBytes(bytesChart.written)} written · ${formatBytes(bytesChart.restored)} restored`}
              >
                <StackedBarChart
                  label="Bytes written and restored"
                  unit={bytesChart.unit}
                  mode="grouped"
                  data={bytesChart.data}
                  series={BYTES_SERIES}
                />
              </ChartCard>

              <Panel className="col-span-12" title="Cache health">
                <div className="grid gap-3">
                  <Disclosure className="-mx-2.5" title="How to read these counters">
                    <p className="max-w-[72ch] text-body text-secondary">{HEALTH_HELP}</p>
                  </Disclosure>
                  <StatGroup label="Cache health">
                    <StatTile
                      label="Corruptions"
                      value={loading ? null : formatNumber(view.health.corruptions)}
                      loading={loading}
                      held={held.held}
                      hint={
                        <Alarm on={corruptionsSeen}>
                          {corruptionsSeen
                            ? `cumulative max ${formatNumber(view.health.corruptionsTotal)}: investigate`
                            : 'none seen (acceptance bar: 0)'}
                        </Alarm>
                      }
                    />
                    <StatTile
                      label="Queue drops"
                      value={loading ? null : formatNumber(view.health.queueDrops)}
                      loading={loading}
                      held={held.held}
                      hint={
                        <Alarm on={view.health.queueDropsTotal > 0}>
                          {view.showSidecarHealth
                            ? `cumulative max ${formatNumber(view.health.queueDropsTotal)} · ${formatNumber(view.health.enqueued)} objects enqueued · ${formatNumber(sidecar.written)} ${plural(sidecar.written, 'sidecar', 'sidecars')} among them, ${formatNumber(sidecarQueueDrops)} of the drops`
                            : `cumulative max ${formatNumber(view.health.queueDropsTotal)} · ${formatNumber(view.health.enqueued)} objects enqueued`}
                        </Alarm>
                      }
                    />
                    <StatTile
                      label="Write errors"
                      value={loading ? null : formatNumber(view.health.writeErrors)}
                      loading={loading}
                      held={held.held}
                      hint={
                        <Alarm on={writeErrorsSeen}>
                          {writeErrorsSeen
                            ? `cumulative max ${formatNumber(view.health.writeErrorsTotal)}: the cache folder is refusing writes`
                            : 'none seen (writes are landing)'}
                        </Alarm>
                      }
                    />
                    <StatTile
                      label="Restore declines"
                      value={loading ? null : formatNumber(declines)}
                      loading={loading}
                      held={held.held}
                      hint="refused before lookup · not counted as a lookup"
                    />
                    {showSidecarTiles ? (
                      <>
                        <StatTile
                          label="Sidecar captures"
                          value={loading ? null : formatNumber(sidecar.captures)}
                          loading={loading}
                          held={held.held}
                          hint={<Alarm on={sidecar.stranded}>{capturesHint}</Alarm>}
                          footer={
                            loading ? (
                              <Placeholder height={6} radius="pill" />
                            ) : sidecar.captures > 0 && !sidecar.stranded ? (
                              <SplitBar
                                size="dense"
                                legend={false}
                                label="Capture outcomes"
                                total={sidecar.captures}
                                segments={[
                                  { key: 'written', label: 'Written', value: sidecar.written, color: SERIES_A },
                                  {
                                    key: 'persisted',
                                    label: 'Already on disk',
                                    value: sidecar.persisted,
                                    color: SERIES_B,
                                  },
                                  {
                                    key: 'noAnchor',
                                    label: 'No anchor',
                                    value: sidecar.noAnchor,
                                    color: 'var(--model-other)',
                                  },
                                ]}
                              />
                            ) : undefined
                          }
                        />
                        <StatTile
                          label="Sidecar installs"
                          value={loading ? null : formatNumber(sidecar.installed)}
                          loading={loading}
                          held={held.held}
                          hint={<Alarm on={sidecar.replayed}>{installsHint}</Alarm>}
                        />
                      </>
                    ) : null}
                    <StatTile
                      label="Evictions"
                      value={loading ? null : formatNumber(view.health.evictions)}
                      loading={loading}
                      held={held.held}
                      hint="objects removed by quota pressure"
                    />
                    {scopeId === 'all' || scopeId === 'paged' ? (
                      <StatTile
                        label="Turns with cache off"
                        value={loading ? null : formatNumber(scope?.disabledTurns ?? 0)}
                        loading={loading}
                        held={held.held}
                        hint="ran without a persistent cache"
                      />
                    ) : null}
                  </StatGroup>
                </div>
              </Panel>
            </>
          ) : null}
        </PageGrid>
      </PageStack>

      {pending === null ? null : (
        <ConfirmDialog
          open
          onOpenChange={(open) => {
            if (!open) setPending(null);
          }}
          {...(pending.kind === 'evict' ? evictContent(pending.days) : clearContent)}
        />
      )}
    </Page>
  );
}
