// The Engine page, put together as pages/engine.tsx puts it: the same sections in the same order, with the one
// process, its default history range (1 hour) and no pool model picked. That page itself reads the Chat host (its
// Unload action) and the URL, so it is not drawn whole: here the Unload action is the app's `useUnload` with no host
// state, which turns it off, as the app does while a turn runs. check-portato-mock compares the shared labels of the
// two files.
import SegmentedControl from '@dashboard/components/arc/segmented-control/segmented-control';
import { pickProcess, procKeyOf, seriesStarts } from '@dashboard/lib/engine-view';
import { useHeld } from '@dashboard/lib/held';
import { useLiveHistory } from '@dashboard/lib/live-history';
import { ENGINE_RANGE_OPTIONS, engineRange } from '@dashboard/lib/range';
import type { ModelsResponse, RuntimeSeries } from '@dashboard/lib/types';
import { useUnload } from '@dashboard/pages/chat/use-unload';
import { FlightSection } from '@dashboard/pages/engine/flight-section';
import { HistorySection } from '@dashboard/pages/engine/history-section';
import { ModelsSection } from '@dashboard/pages/engine/models-section';
import { NowTicker, RateAndMemory } from '@dashboard/pages/engine/now-section';
import { PoolSection } from '@dashboard/pages/engine/pool-section';
import { StatusAlert, StatusBadge, SupervisorPanel } from '@dashboard/pages/engine/process-section';
import { Page, PageHeader, PageStack } from '@dashboard/shell/page';

import { useRuntimeLive } from './live.mock';
import { useJson } from './use-api.mock';

const noop = (): void => {};
const range = engineRange('1h');

export function EngineView() {
  const live = useRuntimeLive();
  const unload = useUnload(null);
  const history = useLiveHistory();
  const seriesState = useJson<RuntimeSeries>(
    `/runtime/series?from=${String(range.from)}&to=${String(range.to)}&bucketMs=${String(range.bucketMs)}`,
  );
  const series = useHeld(seriesState);
  const locals = useJson<ModelsResponse>('/models');
  const process = pickProcess(live, null);
  const procKey = process === null ? null : procKeyOf(process);
  // The site starts and stops no engine.
  const change = undefined;
  const rangeControl = (
    <SegmentedControl label="History range" options={ENGINE_RANGE_OPTIONS} value="1h" onValueChange={noop} />
  );

  return (
    <Page>
      <PageHeader
        title="Engine"
        description="The inference process, live."
        meta={<StatusBadge status={live?.status} change={change} />}
      />
      <StatusAlert live={live} process={process} />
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
              modelUrl={() => '/engine'}
              unload={process.host === 'desktop' ? unload.control : undefined}
            />
          </>
        )}
      </PageStack>
      <PoolSection
        series={series.data}
        state="ready"
        procKey={procKey}
        process={process}
        model={null}
        onModelChange={noop}
        rangeControl={rangeControl}
      />
      <HistorySection
        series={series.data}
        state="ready"
        live={live}
        starts={series.data === undefined ? range.starts : seriesStarts(series.data)}
        rangeControl={rangeControl}
      />
      {live?.supervisor == null ? null : <SupervisorPanel supervisor={live.supervisor} />}
    </Page>
  );
}
