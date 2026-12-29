// The Models page, put together as pages/models.tsx puts its `ModelsPage`: the header, the four tiles, the local
// models, the recommended list and the System One list, from the same hooks. That page itself registers palette
// commands (shell/commands.ts), reads the home folder and holds the model drawer, so it is not drawn whole; the drawer
// stays closed here. `loadedNow` is the page's own function, copied. check-portato-mock compares the shared labels
// of the two files.
import { StatGroup, StatTile } from '@dashboard/components/arc-x/stat-tile/stat-tile';
import { Button } from '@dashboard/components/arc/button/button';
import { catalogItemForHost, modelPresent } from '@dashboard/lib/catalog';
import { formatBytes, formatBytesParts, formatCount } from '@dashboard/lib/format';
import { storeText } from '@dashboard/lib/gmail-view';
import { useHost } from '@dashboard/lib/host';
import { joinModelUsage } from '@dashboard/lib/model-usage';
import { alignedRange } from '@dashboard/lib/range';
import type {
  CatalogResponse,
  CatalogUpdatesResponse,
  MetricsSummary,
  MetricsTimeseries,
  ModelsResponse,
  RuntimeLive,
} from '@dashboard/lib/types';
import { CatalogEntryCard, CatalogGrid, useChosenBuilds } from '@dashboard/pages/models/catalog';
import { LocalModels, type UsageView } from '@dashboard/pages/models/local-models';
import { useModelDownloads } from '@dashboard/pages/models/use-model-downloads';
import { Page, PageHeader, PageSection, PageStack } from '@dashboard/shell/page';
import { Link } from 'react-router-dom';

import { useRuntimeLive } from './live.mock';
import { useJson } from './use-api.mock';

const noop = (): void => {};
const range = alignedRange('30d');

function loadedNow(live: RuntimeLive | undefined): { value: string | null; hint: string } {
  if (live === undefined) return { value: null, hint: 'no live status yet' };
  if (live.status === 'stopped') return { value: '0', hint: 'inference stopped' };
  const names = new Set<string>();
  let inFlight = 0;
  for (const process of live.processes) {
    if (process.status !== 'running') continue;
    for (const model of process.models) {
      names.add(model.name);
      inFlight += model.inFlight;
    }
  }
  return {
    value: formatCount(names.size),
    hint: inFlight > 0 ? `${formatCount(inFlight)} turn${inFlight === 1 ? '' : 's'} in flight` : 'idle',
  };
}

export function ModelsView() {
  const catalog = useJson<CatalogResponse>('/catalog');
  const hostState = useHost();
  const models = useJson<ModelsResponse>('/models');
  const updates = useJson<CatalogUpdatesResponse>('/catalog/updates');
  const downloads = useModelDownloads(models, catalog, updates, hostState);
  const scope = `from=${String(range.from)}&to=${String(range.to)}`;
  const summary = useJson<MetricsSummary>(`/metrics/summary?${scope}`, { live: true });
  const series = useJson<MetricsTimeseries>(`/metrics/timeseries?${scope}&bucket=day&groupBy=model`, {
    live: true,
  });
  const live = useRuntimeLive();
  const { chosen, choose } = useChosenBuilds();

  const localModels = models.data?.models ?? [];
  const companions = models.data?.companions ?? [];
  const usage = joinModelUsage(localModels, summary.data);
  const view: UsageView = {
    usage,
    points: series.data?.points,
    starts: range.starts,
    loading: false,
    failed: false,
    usageFailed: false,
    retry: noop,
  };
  const host = hostState.data;
  const catalogItems = (catalog.data?.items ?? []).flatMap((item) => {
    const offered = catalogItemForHost(item, host);
    return offered === undefined ? [] : [offered];
  });
  const chatCatalogItems = catalogItems.filter((item) => item.category !== 'systemone');
  const systemOneCatalogItems = catalogItems.filter((item) => item.category === 'systemone');
  const present = chatCatalogItems.filter(modelPresent).length;
  const systemOnePresent = systemOneCatalogItems.filter(modelPresent).length;

  const totalBytes = [...localModels, ...companions].reduce((sum, model) => sum + model.sizeBytes, 0);
  const disk = formatBytesParts(totalBytes);
  const diskHint =
    host !== undefined && host.diskFreeBytes !== null
      ? `${formatBytes(host.diskFreeBytes)} free`
      : companions.length > 0
        ? 'including companions'
        : undefined;
  let used = 0;
  for (const model of localModels) if ((usage.get(model.name)?.turns ?? 0) > 0) used += 1;
  const loaded = loadedNow(live);
  const usageTile = {
    value: `${formatCount(used)} of ${formatCount(localModels.length)}`,
    hint: used < localModels.length ? `${formatCount(localModels.length - used)} not used` : 'all in use',
  };

  return (
    <Page>
      <PageHeader
        title="Models"
        description={storeText('Checkpoints on {device} and the recommended list.', {}, 'mac')}
      />

      <PageStack>
        <StatGroup label="Models summary">
          <StatTile
            label="Installed"
            value={formatCount(localModels.length)}
            hint={companions.length > 0 ? `${formatCount(companions.length)} companion weights` : undefined}
          />
          <StatTile label="On disk" value={disk.value} unit={disk.unit} hint={diskHint} />
          <StatTile label="Used in 30 days" value={usageTile.value} hint={usageTile.hint} />
          <StatTile label="Ready now" value={loaded.value} hint={loaded.hint} to="/engine" />
        </StatGroup>

        <LocalModels
          data={models.data}
          loading={false}
          error={undefined}
          retry={noop}
          usage={view}
          live={live}
          focus={null}
          onDeleted={noop}
        />
      </PageStack>

      <div id="recommended-models" className="min-w-0">
        <PageSection
          title="Recommended models"
          description="Curated checkpoints. Install downloads into the models directory."
          actions={
            <span className="flex flex-wrap items-center justify-end gap-2">
              <span className="text-body text-secondary tabular-nums">
                {`${formatCount(present)} of ${formatCount(chatCatalogItems.length)} installed`}
              </span>
              <Button type="button" variant="ghost" size="sm" onClick={noop}>
                Check for updates
              </Button>
            </span>
          }
        >
          <CatalogGrid>
            {chatCatalogItems.map((item) => (
              <CatalogEntryCard
                key={item.label}
                item={item}
                downloads={downloads}
                host={host}
                chosen={chosen}
                choose={choose}
              />
            ))}
          </CatalogGrid>
        </PageSection>
      </div>

      {systemOneCatalogItems.length > 0 ? (
        <div id="system-one-models" className="min-w-0">
          <PageSection
            title="System One models"
            description="Clairic & CLEF checkpoints for structured extraction, forecasting, and calibrated decisions."
            actions={
              <span className="flex flex-wrap items-center justify-end gap-3">
                <span className="text-body text-secondary tabular-nums">
                  {`${formatCount(systemOnePresent)} of ${formatCount(systemOneCatalogItems.length)} installed`}
                </span>
                <Link className="link text-body" to="/system-one">
                  Open System One
                </Link>
              </span>
            }
          >
            <CatalogGrid>
              {systemOneCatalogItems.map((item) => (
                <CatalogEntryCard
                  key={item.label}
                  item={item}
                  downloads={downloads}
                  host={host}
                  chosen={chosen}
                  choose={choose}
                  systemOne
                />
              ))}
            </CatalogGrid>
          </PageSection>
        </div>
      ) : null}
    </Page>
  );
}
