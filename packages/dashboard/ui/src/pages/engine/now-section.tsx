import { useMemo, type ReactElement } from 'react';

import { PHASE_BANDS } from '../../components/arc-x/activity-strip/phase-stack';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { LiveStream, type LiveStreamReadout } from '../../components/arc-x/live-stream/live-stream';
import { EngineStateBadge } from '../../components/arc-x/live-turn-row/live-turn-row';
import { MetricTicker, type TickerItem } from '../../components/arc-x/metric-ticker/metric-ticker';
import { Panel } from '../../components/arc-x/panel/panel';
import { Meter, SplitBar } from '../../components/arc-x/split-bar/split-bar';
import { Badge } from '../../components/arc/badge/badge';
import { fill } from '../../lib/chat-strings';
import { ENGINE } from '../../lib/engine-strings';
import { engineState, memUsed, nowItems, procKeyOf, rateText, stackPoints } from '../../lib/engine-view';
import { formatBytes, formatDuration, formatNumber, formatTps } from '../../lib/format';
import type { LiveSample } from '../../lib/live-history';
import { LANES, METRIC } from '../../lib/metric-strings';
import { axisNumber } from '../../lib/metrics-view';
import { SERIES_A, SERIES_B, SERIES_C } from '../../lib/series';
import type { RuntimeLive, RuntimeLiveGovernor, RuntimeProcessLive, RuntimeSeries } from '../../lib/types';
import { PageGrid } from '../../shell/page';

function HostPressureValue({ governor }: { governor: RuntimeLiveGovernor }): ReactElement {
  const M = ENGINE.memoryPressure;
  const spare =
    governor.hostSpareBytes === null ? null : fill(M.spareHint, { spare: formatBytes(governor.hostSpareBytes) });
  const critical = governor.pressure === 'critical' || governor.hostPressure === 'critical';
  const elevated = governor.pressure === 'warning' || governor.hostPressure === 'warning' || !governor.growthAllowed;
  if (critical) {
    return (
      <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
        <Badge size="sm" tone="danger">
          {M.critical}
        </Badge>
        {spare}
      </span>
    );
  }
  if (elevated || governor.publicationsRefused > 0) {
    return (
      <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
        <Badge size="sm" tone="warning">
          {elevated ? M.high : M.cacheLimited}
        </Badge>
        {spare}
      </span>
    );
  }
  return <>{spare === null ? M.normal : `${M.normal} · ${spare}`}</>;
}

function governorMemoryRows(governor: RuntimeLiveGovernor | null): KeyValueItem[] {
  if (governor === null) return [];
  const M = ENGINE.memoryPressure;
  const rows: KeyValueItem[] = [
    {
      key: 'host-memory',
      label: M.hostMemory,
      value: <HostPressureValue governor={governor} />,
      hint:
        governor.hostSpareReserveBytes > 0
          ? fill(M.reserveHint, { reserve: formatBytes(governor.hostSpareReserveBytes) })
          : undefined,
      numeric: true,
    },
  ];
  if (governor.publicationsRefused > 0 || governor.diskStatePublications > 0) {
    const refusedText =
      governor.publicationsRefused > 0
        ? fill(M.refusedCount, {
            n: formatNumber(governor.publicationsRefused),
            saveNoun: governor.publicationsRefused === 1 ? 'save' : 'saves',
          })
        : null;
    const spilledText =
      governor.diskStatePublications > 0
        ? fill(M.spilledCount, { n: formatNumber(governor.diskStatePublications) })
        : null;
    rows.push({
      key: 'prefix-cache',
      label: M.prefixCache,
      value:
        refusedText !== null ? (
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <Badge size="sm" tone="warning">
              {M.cacheLimited}
            </Badge>
            {refusedText}
          </span>
        ) : (
          spilledText
        ),
      hint: refusedText !== null ? (spilledText ?? undefined) : undefined,
      numeric: true,
    });
  }
  if (governor.metalOutOfMemory > 0) {
    const critical = governor.pressure === 'critical' || governor.hostPressure === 'critical';
    rows.push({
      key: 'metal-oom',
      label: M.metalOom,
      value: (
        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
          <Badge size="sm" tone={critical ? 'danger' : 'warning'}>
            {critical ? M.critical : M.recovered}
          </Badge>
          {fill(M.oomCount, { n: formatNumber(governor.metalOutOfMemory) })}
        </span>
      ),
      numeric: true,
    });
  }
  return rows;
}

export function NowTicker({
  live,
  process,
  history,
}: {
  live: RuntimeLive | undefined;
  process: RuntimeProcessLive | null;
  history: readonly LiveSample[];
}): ReactElement {
  const items = useMemo((): TickerItem[] => {
    if (live === undefined || process === null) return [];
    return nowItems(process, history, live.now).map((item) =>
      item.key === 'mem'
        ? {
            ...item,
            footer: (
              <Meter
                size="thin"
                label="MLX memory against the wired limit"
                value={memUsed(process)}
                max={process.mem.wiredLimit > 0 ? process.mem.wiredLimit : null}
                formatValue={formatBytes}
              />
            ),
          }
        : item,
    );
  }, [live, process, history]);
  const stale = process?.status === 'unresponsive' ? `${formatDuration(process.ageMs)} ago` : undefined;
  const turns = process !== null && process.models.some((model) => model.inFlight > 0);
  return <MetricTicker label="Now" items={items} loading={live === undefined} stale={stale} live={turns} />;
}

export function RateAndMemory({
  live,
  process,
  history,
  series,
}: {
  live: RuntimeLive;
  process: RuntimeProcessLive;
  history: readonly LiveSample[];
  series: RuntimeSeries | undefined;
}): ReactElement {
  const points = useMemo(
    () =>
      history
        .filter((sample) => sample.pid === process.pid)
        .map((sample) => ({ t: sample.t, value: sample.outputTps })),
    [history, process.pid],
  );
  const stack = useMemo(() => stackPoints(history, process.pid), [history, process.pid]);
  const running = process.status === 'running';
  const state = engineState(process);
  // A readout whose phase no lane is in now shows the last window, not this instant: drawn quiet.
  const readouts: LiveStreamReadout[] = [
    {
      key: 'out',
      label: METRIC.outputRate.label,
      value: rateText(process.rates.outputTps),
      unit: METRIC.outputRate.unit,
      tip: METRIC.outputRate.tip,
      quiet: state.lanes.decode === 0,
    },
    {
      key: 'prefill',
      label: METRIC.prefillSpeed.label,
      value: rateText(process.rates.prefillTps),
      unit: METRIC.prefillSpeed.unit,
      tip: METRIC.prefillSpeed.tip,
      quiet: state.lanes.prefill === 0,
    },
  ];
  const mem = process.mem;
  const kvPool = typeof mem.kvPool === 'number' && Number.isFinite(mem.kvPool) && mem.kvPool > 0 ? mem.kvPool : 0;
  const hasKvPool = kvPool > 0;
  const physFootprint =
    typeof mem.physFootprint === 'number' && Number.isFinite(mem.physFootprint) && mem.physFootprint > 0
      ? mem.physFootprint
      : null;
  const peakPhysFootprint =
    typeof mem.peakPhysFootprint === 'number' && Number.isFinite(mem.peakPhysFootprint) && mem.peakPhysFootprint > 0
      ? mem.peakPhysFootprint
      : null;
  const threshold =
    peakPhysFootprint !== null
      ? { value: peakPhysFootprint, label: 'Peak footprint' }
      : { value: mem.peak, label: 'MLX peak' };
  const key = procKeyOf(process);
  const proc = series?.procs.find((row) => row.procKey === key);
  const pools = series?.sched.filter((row) => row.procKey === key) ?? [];
  const poolBytes = pools.reduce((sum, row) => sum + row.latest.memoryCapacityBytes, 0);
  return (
    <PageGrid>
      <Panel className="col-span-12 @md:col-span-7" ariaLabel={METRIC.outputRate.label}>
        <LiveStream
          key={key}
          label={METRIC.outputRate.label}
          unit={METRIC.outputRate.unit}
          points={points}
          nowMs={live.now}
          live={running}
          state={<EngineStateBadge state={state.key} lanes={state.lanes} live={running} />}
          readouts={readouts}
          stack={{ label: LANES.byPhase, unit: LANES.unit, bands: PHASE_BANDS, points: stack }}
          formatValue={formatTps}
          formatTick={axisNumber}
          height={160}
        />
      </Panel>
      <Panel className="col-span-12 @md:col-span-5" title="Memory">
        <div className="grid gap-3">
          <SplitBar
            size="tall"
            label="MLX memory"
            total={mem.wiredLimit > 0 ? mem.wiredLimit : null}
            unknownLabel="limit unknown"
            formatValue={formatBytes}
            segments={[
              { key: 'active', label: 'MLX active', value: mem.active, color: SERIES_A },
              ...(hasKvPool ? [{ key: 'kvPool', label: 'KV cache pool', value: kvPool, color: SERIES_C }] : []),
              { key: 'cache', label: 'MLX cache (reusable)', value: mem.cache, color: SERIES_B },
            ]}
            threshold={threshold}
          />
          <KeyValue
            layout="rows"
            ariaLabel="Memory"
            items={[
              {
                key: 'peak',
                label: 'MLX peak',
                labelTip: 'Highest MLX active allocation since start. Excludes the paged KV cache pool.',
                value: formatBytes(mem.peak),
                hint: 'highest since start',
                numeric: true,
              },
              ...(peakPhysFootprint !== null
                ? [
                    {
                      key: 'peak-footprint',
                      label: 'Peak footprint',
                      labelTip:
                        'Highest physical memory charged to the engine process by the OS since start (MLX, KV cache pool, driver, and host heap).',
                      value: formatBytes(peakPhysFootprint),
                      hint: 'highest since start',
                      numeric: true,
                    },
                  ]
                : []),
              {
                key: 'limit',
                label: 'Wired limit',
                value: mem.wiredLimit > 0 ? formatBytes(mem.wiredLimit) : null,
                numeric: true,
              },
              ...(physFootprint !== null
                ? [
                    {
                      key: 'phys-footprint',
                      label: 'Physical footprint',
                      labelTip:
                        'Total physical memory charged to the engine process by the OS (MLX, KV cache pool, driver, and host heap).',
                      value: formatBytes(physFootprint),
                      numeric: true,
                    },
                  ]
                : []),
              {
                key: 'rss',
                label: 'Process RSS',
                labelTip:
                  'Pages currently mapped in the CPU page table (host heap, libraries, and CPU-touched shared Metal buffers). Overlaps with MLX active and KV cache pool rather than adding to them.',
                value: formatBytes(mem.rss),
                numeric: true,
              },
              {
                key: 'ram',
                label: 'Physical RAM',
                value: proc?.totalMemBytes == null ? null : formatBytes(proc.totalMemBytes),
                numeric: true,
              },
              { key: 'chip', label: 'Chip', value: proc?.chip ?? null, numeric: true },
              ...(mem.kvPool == null
                ? [
                    {
                      key: 'pools',
                      label: ENGINE.memory.pools,
                      value: pools.length === 0 ? null : formatBytes(poolBytes),
                      hint:
                        pools.length === 0
                          ? undefined
                          : pools.length === 1
                            ? ENGINE.memory.poolsHintOne
                            : fill(ENGINE.memory.poolsHint, { n: formatNumber(pools.length) }),
                      numeric: true,
                    },
                  ]
                : []),
              ...governorMemoryRows(process.governor),
            ]}
          />
        </div>
      </Panel>
    </PageGrid>
  );
}
