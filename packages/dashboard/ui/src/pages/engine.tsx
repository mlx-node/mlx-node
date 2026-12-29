import { useEffect, useMemo, useRef, useState, type ReactElement } from 'react';
import { useSearchParams } from 'react-router-dom';

import { ButtonLink } from '../components/arc-x/button-link/button-link';
import { CompactField } from '../components/arc-x/compact-field/compact-field';
import { Badge } from '../components/arc/badge/badge';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import SegmentedControl from '../components/arc/segmented-control/segmented-control';
import { Select } from '../components/arc/select/select';
import { StartHostEngineButton } from '../components/host-engine-button';
import { fill } from '../lib/chat-strings';
import { ENGINE } from '../lib/engine-strings';
import { engineSummary, governorAlertKind, HOST_WORD, pickProcess, procKeyOf, seriesStarts } from '../lib/engine-view';
import { useHeld } from '../lib/held';
import { useHost } from '../lib/host';
import { useDataVersion, useRuntimeLive } from '../lib/live';
import { useLiveHistory } from '../lib/live-history';
import { ENGINE_RANGE_OPTIONS, engineRange, isEngineRangeKey, type EngineRangeKey } from '../lib/range';
import { activeHostName, useRemoteSnapshot, type ManagedHostInfo, type RemoteState } from '../lib/remote';
import { errorReason, hostApiPath, useHostEngineAction, useHostEngineOff } from '../lib/remote-engine';
import type { ModelsResponse, RuntimeSeries } from '../lib/types';
import { LIVE_REFETCH_FAST_MS, useJson } from '../lib/use-api';
import { Page, PageHeader, PageStack } from '../shell/page';
import { useChatHost } from './chat/use-chat-host';
import { useUnload } from './chat/use-unload';
import { useEngineControl } from './engine/engine-control';
import { FlightSection } from './engine/flight-section';
import { HistorySection } from './engine/history-section';
import { HostEngineControl } from './engine/host-engine-control';
import { ModelsSection } from './engine/models-section';
import { NowTicker, RateAndMemory } from './engine/now-section';
import { PoolSection } from './engine/pool-section';
import { MemoryPressureAlert, StatusAlert, StatusBadge, SupervisorPanel } from './engine/process-section';

const SUMMARY_EVERY_MS = 10_000;

/** What the paired host `hostId` says of itself, read again whenever the Remote Engine changes; null for no host. */
function useManagedHost(
  hostId: string | null,
  remote: RemoteState | null,
): { control: boolean; tooOld: boolean } | null {
  // With no host to ask this is the read `useHost` shares.
  const info = useJson<ManagedHostInfo>(hostId === null ? '/host' : hostApiPath(hostId, 'host'));
  const state = `${remote?.active.status ?? ''}:${remote?.active.engineOff ?? ''}`;
  const seen = useRef(state);
  const { reload } = info;
  useEffect(() => {
    if (seen.current === state) return;
    seen.current = state;
    if (hostId !== null) reload();
  }, [state, hostId, reload]);
  if (hostId === null) return null;
  return {
    control: info.data?.engineControl === true,
    tooOld: info.data === undefined && errorReason(info.error) === 'host-too-old',
  };
}

function EngineContent({
  remote,
  remoteHostLabel,
  remoteHostKind,
}: {
  /** The state of the Remote Engine in use; null on this device's own engine. */
  remote: RemoteState | null;
  remoteHostLabel: string | null;
  remoteHostKind: 'portato' | 'mlx-serve' | null;
}): ReactElement {
  const remoteEngine = remote?.active ?? null;
  const [params, setSearch] = useSearchParams();
  const live = useRuntimeLive();
  const unload = useUnload(useChatHost().state);
  const history = useLiveHistory();
  const dataVersion = useDataVersion();
  const rawPid = params.get('pid');
  const pidParam = rawPid === null ? null : Number.parseInt(rawPid, 10);
  const pid = pidParam !== null && Number.isFinite(pidParam) ? pidParam : null;
  const rawHistory = params.get('history');
  const historyKey: EngineRangeKey = rawHistory !== null && isEngineRangeKey(rawHistory) ? rawHistory : '1h';
  const poolModel = params.get('model');

  const setParams = (updates: Readonly<Record<string, string | null>>): void => {
    setSearch(
      (current) => {
        const next = new URLSearchParams(current);
        for (const [key, value] of Object.entries(updates)) {
          if (value === null) next.delete(key);
          else next.set(key, value);
        }
        return next;
      },
      { replace: true },
    );
  };
  const modelUrl = (name: string): string => {
    const next = new URLSearchParams(params);
    next.set('model', name);
    return `/engine?${next.toString()}`;
  };

  // A data event re-aligns the window; inside one bucket the request path stays equal.
  const range = useMemo(() => engineRange(historyKey), [historyKey, dataVersion]);
  const seriesState = useJson<RuntimeSeries>(
    `/runtime/series?from=${String(range.from)}&to=${String(range.to)}&bucketMs=${String(range.bucketMs)}`,
    { live: { minIntervalMs: LIVE_REFETCH_FAST_MS } },
  );
  const series = useHeld(seriesState);
  const locals = useJson<ModelsResponse>('/models');

  const process = pickProcess(live, pid);
  const choices = (live?.processes ?? []).filter((item) => item.status !== 'dead');
  const procKey = process === null ? null : procKeyOf(process);
  const self = useHost();
  const engine = useEngineControl(live, process, remote === null && self.data?.engineControl === true);
  const managed = useManagedHost(remoteHostKind === 'portato' ? (remoteEngine?.hostId ?? null) : null, remote);
  const hostAction = useHostEngineAction(remote);
  const off = useHostEngineOff(remote);
  const noModels = remote === null && locals.data?.models.length === 0;
  const change =
    hostAction === 'stop'
      ? 'stopping'
      : engine.kind === 'starting' || engine.kind === 'stopping'
        ? engine.kind
        : undefined;

  const [summary, setSummary] = useState<{ text: string; at: number; status: string | null }>({
    text: '',
    at: 0,
    status: null,
  });
  useEffect(() => {
    if (live === undefined) {
      if (summary.status !== null) setSummary({ text: '', at: 0, status: null });
      return;
    }
    const statusKey = `${live.status}:${governorAlertKind(process?.governor ?? null)}`;
    const statusChanged = summary.status !== statusKey;
    if (!statusChanged && live.now - summary.at < SUMMARY_EVERY_MS) return;
    setSummary({ text: engineSummary(live, process), at: live.now, status: statusKey });
  }, [live, process, summary]);

  const seriesChart =
    series.data === undefined
      ? seriesState.error !== undefined
        ? ('error' as const)
        : ('loading' as const)
      : series.held
        ? ('held' as const)
        : ('ready' as const);
  const seriesError =
    seriesState.error === undefined ? undefined : { message: seriesState.error.message, retry: seriesState.reload };

  const rangeControl = (
    <SegmentedControl
      label="History range"
      options={ENGINE_RANGE_OPTIONS}
      value={historyKey}
      onValueChange={(value) => {
        if (isEngineRangeKey(value)) setParams({ history: value === '1h' ? null : value });
      }}
    />
  );

  return (
    <Page busy={live === undefined || seriesState.loading}>
      <PageHeader
        title="Engine"
        description="The inference process, live."
        meta={<StatusBadge status={off?.status ?? live?.status} change={change} />}
        controls={
          choices.length >= 2 ? (
            <CompactField>
              <Select
                label="Process"
                menuWidth="content"
                options={choices.map((item) => ({
                  value: String(item.pid),
                  label: `${HOST_WORD[item.host]} · :${String(item.port)} · pid ${String(item.pid)}`,
                }))}
                value={process === null ? undefined : String(process.pid)}
                onValueChange={(value) => setParams({ pid: value })}
              />
            </CompactField>
          ) : undefined
        }
        actions={
          remote === null || remoteHostLabel === null ? (
            (engine.button ?? undefined)
          ) : (
            <>
              <Badge size="sm" tone="info">{`Remote · ${remoteHostLabel}`}</Badge>
              {managed?.control === true ? <HostEngineControl remote={remote} live={live} /> : null}
            </>
          )
        }
      />
      <p className="sr-only" aria-live="polite">
        {summary.text}
      </p>
      {off === null ? <StatusAlert live={live} process={process} /> : null}
      <MemoryPressureAlert process={process} />
      {remote !== null && off !== null ? (
        <EmptyState
          title={off.words.title}
          description={managed?.tooOld === true ? ENGINE.host.tooOldHere : off.words.body}
          action={
            managed?.tooOld === true || managed?.control === true ? undefined : (
              <StartHostEngineButton remote={remote} variant="secondary" />
            )
          }
        />
      ) : live !== undefined && process === null ? (
        remoteEngine === null || remoteHostLabel === null ? (
          noModels ? (
            <EmptyState
              title={ENGINE.noModels.title}
              description={ENGINE.noModels.body}
              action={
                <ButtonLink to="/models" size="sm">
                  {ENGINE.noModels.open}
                </ButtonLink>
              }
            />
          ) : (
            <EmptyState
              title="Inference is not running"
              description="Live status appears here when the engine starts."
            />
          )
        ) : live.status === 'starting' || remoteEngine.status === 'connecting' ? (
          <EmptyState title={`Connecting to ${remoteHostLabel}…`} description="Waiting for the remote engine status." />
        ) : live.status === 'unresponsive' ||
          remoteEngine.status === 'reconnecting' ||
          remoteEngine.status === 'error' ? (
          <EmptyState
            title={`Cannot reach ${remoteHostLabel}`}
            description={remoteEngine.error ?? 'Waiting for the remote engine to come back online.'}
          />
        ) : (
          <EmptyState
            title={fill(ENGINE.host.off['engine-stopped'].title, { host: remoteHostLabel })}
            description={`Start the engine on ${remoteHostLabel} to see live metrics here.`}
          />
        )
      ) : (
        <PageStack>
          <NowTicker live={live} process={process} history={history} />
          {live === undefined || process === null ? null : (
            <>
              <RateAndMemory live={live} process={process} history={history} series={series.data} />
              <FlightSection process={process} now={live.now} />
              <ModelsSection
                process={process}
                now={live.now}
                locals={locals.data?.models}
                modelUrl={modelUrl}
                unload={process.host === 'desktop' ? unload.control : undefined}
                ownEngine={remote === null && process.host === 'desktop'}
                noModels={noModels}
              />
            </>
          )}
        </PageStack>
      )}
      <PoolSection
        series={series.data}
        state={seriesChart}
        error={series.data === undefined ? seriesError : undefined}
        procKey={procKey}
        process={process}
        model={poolModel}
        onModelChange={(name) => setParams({ model: name })}
        rangeControl={rangeControl}
      />
      <HistorySection
        series={series.data}
        state={seriesChart}
        error={series.data === undefined ? seriesError : undefined}
        live={live}
        starts={series.data === undefined ? range.starts : seriesStarts(series.data)}
        rangeControl={rangeControl}
        remoteHostName={remoteHostLabel}
        remoteHostKind={remoteHostKind}
      />
      {live?.supervisor == null ? null : <SupervisorPanel supervisor={live.supervisor} />}
    </Page>
  );
}

export default function Engine(): ReactElement {
  const remote = useRemoteSnapshot();
  const inUse = remote?.active.mode === 'remote-engine' ? remote : null;
  const remoteEngine = inUse?.active ?? null;
  const remoteHostLabel = inUse === null ? null : activeHostName(inUse);
  const remoteHostKind =
    remoteEngine === null
      ? null
      : (inUse?.savedHosts.find((host) => host.hostId === remoteEngine.hostId)?.kind ?? 'portato');
  const engineSourceKey = remoteEngine === null ? 'local' : `remote-engine:${remoteEngine.hostId ?? ''}`;

  return (
    <EngineContent
      key={engineSourceKey}
      remote={inUse}
      remoteHostLabel={remoteHostLabel}
      remoteHostKind={remoteHostKind}
    />
  );
}
