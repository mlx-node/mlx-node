import { useEffect, useMemo, useRef, useState, type ReactElement } from 'react';
import { Link, useSearchParams } from 'react-router-dom';

import { StatGroup, StatTile } from '../components/arc-x/stat-tile/stat-tile';
import { SwapText } from '../components/arc-x/swap-text/swap-text';
import { Alert } from '../components/arc/alert/alert';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import SegmentedControl from '../components/arc/segmented-control/segmented-control';
import { catalogItemsForHost, modelPresent } from '../lib/catalog';
import { formatBytes, formatBytesParts, formatCount } from '../lib/format';
import { storeText } from '../lib/gmail-view';
import { useHomeDir } from '../lib/home-dir';
import { useDataVersion, useRuntimeLive } from '../lib/live';
import { joinModelUsage } from '../lib/model-usage';
import { tildePath } from '../lib/paths';
import { alignedRange } from '../lib/range';
import { deviceKindNoun, useRemoteSnapshot } from '../lib/remote';
import { errorReason } from '../lib/remote-engine';
import { toast } from '../lib/toast';
import type { MetricsSummary, MetricsTimeseries, ModelsResponse, RuntimeLive } from '../lib/types';
import { useJson } from '../lib/use-api';
import { useCommands, type AppCommand } from '../shell/commands';
import { Page, PageHeader, PageSection, PageStack } from '../shell/page';
import {
  buildFullName,
  CatalogCardPlaceholder,
  CatalogDownloadAction,
  CatalogEntryCard,
  CatalogGrid,
  JobFollower,
  useChosenBuilds,
} from './models/catalog';
import { LocalModels, type UsageView } from './models/local-models';
import { ModelDrawer } from './models/model-drawer';
import { type ManagedHost, managedHostOf, useModelsSource } from './models/models-source';
import { entryDownloads, useModelDownloads } from './models/use-model-downloads';
import Onboarding from './onboarding';

export type { ModelDownloadError } from './models/use-model-downloads';

const CHECK_NOTE_MS = 6_000;

const NO_USAGE: UsageView = {
  usage: new Map(),
  points: undefined,
  starts: [],
  loading: false,
  failed: false,
  usageFailed: false,
  retry: () => {},
};

const UNREACHABLE: readonly (string | undefined)[] = [
  'host-unreachable',
  'host-not-ready',
  'sharing-off',
  'not-paired',
  'outcome-unknown',
];

function hostTroubleTitle(error: Error, host: string): string {
  return UNREACHABLE.includes(errorReason(error)) ? `Cannot reach ${host}` : `Could not load the models on ${host}`;
}

/** The host of the Remote Engine answers, with its engine on or off. */
function useHostAnswers(): boolean {
  const active = useRemoteSnapshot()?.active;
  return active !== undefined && (active.status === 'connected' || active.engineOff !== undefined);
}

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

/** The body without the checkpoint the runtime just deleted, so its row and its bytes leave at once. */
export function withoutEntry(body: ModelsResponse, name: string): ModelsResponse {
  return {
    ...body,
    models: body.models.filter((model) => model.name !== name),
    ...(body.companions === undefined
      ? {}
      : { companions: body.companions.filter((companion) => companion.name !== name) }),
  };
}

/** After a check the user asked for: one short line, gone after a few seconds. */
function useCheckNote(updates: { refreshing: boolean; loading: boolean; error: Error | undefined }) {
  const [asked, setAsked] = useState(false);
  const [note, setNote] = useState<'ok' | 'error' | null>(null);
  const busy = updates.refreshing || updates.loading;
  if (asked && !busy) {
    setAsked(false);
    setNote(updates.error === undefined ? 'ok' : 'error');
  }
  useEffect(() => {
    if (note === null) return;
    const handle = setTimeout(() => setNote(null), CHECK_NOTE_MS);
    return () => clearTimeout(handle);
  }, [note]);
  return { note, ask: () => setAsked(true) };
}

export default function Models({ onboarding = false }: { onboarding?: boolean }): ReactElement {
  return onboarding ? <OnboardingModels /> : <ModelsPage />;
}

function OnboardingModels(): ReactElement {
  const { models, catalog, host, updates } = useModelsSource(undefined);
  const downloads = useModelDownloads(models, catalog, updates, host);
  return (
    <Onboarding
      catalog={catalog}
      models={models}
      host={host}
      activeSlugs={Object.keys(downloads.active)}
      downloadError={downloads.downloadError}
      downloadsLoading={downloads.downloadsLoading}
      downloadsError={downloads.downloadsError}
      reloadDownloads={downloads.reloadDownloads}
      renderDownload={(build, entry, modelName) => {
        const buildProps = downloads.downloadProps(build);
        const draftProps = entry.draft === undefined ? undefined : entryDownloads(downloads, entry).draft;
        return (
          <>
            {buildProps.job !== undefined && draftProps?.job !== undefined ? (
              <JobFollower download={draftProps} />
            ) : null}
            {buildProps.job === undefined && draftProps?.job !== undefined && entry.draft !== undefined ? (
              <CatalogDownloadAction
                key={entry.draft.slug}
                {...draftProps}
                buildName={entry.draft.label}
                modelName={entry.draft.label}
                cleanupName={entry.draft.label}
                host={host.data}
                prominent
                installLabel="Download companion"
                settlingLabel="Checking download…"
              />
            ) : (
              <CatalogDownloadAction
                key={build.slug}
                {...buildProps}
                buildName={build.id}
                modelName={modelName}
                cleanupName={buildFullName(entry, build)}
                host={host.data}
                prominent
                installLabel="Download model"
                settlingLabel="Checking download…"
              />
            )}
          </>
        );
      }}
    />
  );
}

/** What the page header says of the lists under it. */
interface ListsState {
  busy: boolean;
  downloading: number;
}

const IDLE_LISTS: ListsState = { busy: false, downloading: 0 };

/** The page: this device's models, and with the Remote Engine of a Portato host that host's, one at a time. */
function ModelsPage(): ReactElement {
  const snapshot = useRemoteSnapshot();
  // Null while the connection to the app's own runtime is down: the page stays on the same device.
  const remote = useRef(snapshot);
  if (snapshot !== null) remote.current = snapshot;
  const host = managedHostOf(remote.current);
  const self = `This ${deviceKindNoun(remote.current?.deviceKind)}`;
  const [params, setParams] = useSearchParams();
  // `focus` names a model of this device.
  const on = params.get('on') === 'this' || params.has('focus') ? undefined : host;
  const [lists, setLists] = useState(IDLE_LISTS);

  const show = (next: string): void => {
    setParams(
      (current) => {
        const out = new URLSearchParams(current);
        out.delete('focus');
        if (next === 'this') out.set('on', 'this');
        else out.delete('on');
        return out;
      },
      { replace: true },
    );
  };
  const jumpToDownload = (): void => {
    const section = document.getElementById('recommended-models');
    section?.scrollIntoView({ block: 'start' });
    const card = section?.querySelector<HTMLElement>('[data-downloading] a');
    card?.focus();
  };

  return (
    <Page busy={lists.busy}>
      <PageHeader
        title="Models"
        description={
          on === undefined
            ? storeText('Checkpoints on {device} and the recommended list.')
            : `Checkpoints on ${on.name} and the recommended list.`
        }
        meta={
          lists.downloading > 0 ? (
            <a
              href="#recommended-models"
              onClick={(event) => {
                event.preventDefault();
                jumpToDownload();
              }}
            >
              <Badge tone="info" size="sm" dot>
                {`${formatCount(lists.downloading)} downloading`}
              </Badge>
            </a>
          ) : undefined
        }
        controls={
          host === undefined ? undefined : (
            <SegmentedControl
              label="Models of"
              value={on === undefined ? 'this' : 'host'}
              onValueChange={show}
              options={[
                {
                  value: 'host',
                  label: '',
                  accessory: (
                    <span className="block max-w-32 truncate sm:max-w-48" title={host.name}>
                      {host.name}
                    </span>
                  ),
                },
                { value: 'this', label: self },
              ]}
            />
          )
        }
      />
      <ModelsOf key={on?.id ?? 'this'} on={on} engineOn={host?.name} onLists={setLists} />
    </Page>
  );
}

interface ModelsOfProps {
  /** The paired host whose models these are; absent for this device. Mounted anew for each. */
  on: ManagedHost | undefined;
  /** The device whose engine this one uses; absent for its own. */
  engineOn: string | undefined;
  onLists: (lists: ListsState) => void;
}

function ModelsOf({ on, engineOn, onLists }: ModelsOfProps): ReactElement {
  const { models, catalog, host: hostState, updates } = useModelsSource(on);
  const downloads = useModelDownloads(models, catalog, updates, hostState, on);
  const dataVersion = useDataVersion();
  const range = useMemo(() => alignedRange('30d'), [dataVersion]);
  const scope = `from=${String(range.from)}&to=${String(range.to)}`;
  const summary = useJson<MetricsSummary>(`/metrics/summary?${scope}`, { live: true });
  const series = useJson<MetricsTimeseries>(`/metrics/timeseries?${scope}&bucket=day&groupBy=model`, {
    live: true,
  });
  const engineLive = useRuntimeLive();
  // The live status is of the engine in use, so it says nothing of this device's models while that is another one.
  const elsewhere = on === undefined && engineOn !== undefined;
  const live = elsewhere ? undefined : engineLive;
  const [params, setParams] = useSearchParams();
  const focus = on === undefined ? params.get('focus') : null;
  const deletedRef = useRef(false);
  const check = useCheckNote(updates);

  const localModels = models.data?.models ?? [];
  const companions = models.data?.companions ?? [];
  const usage = useMemo(() => joinModelUsage(models.data?.models ?? [], summary.data), [models.data, summary.data]);
  const usageFailed = summary.error !== undefined && summary.data === undefined;
  // This device records no usage of a host's own models.
  const view: UsageView =
    on !== undefined
      ? NO_USAGE
      : {
          usage,
          points: series.data?.points,
          starts: range.starts,
          loading:
            (summary.data === undefined && !usageFailed) || (series.data === undefined && series.error === undefined),
          failed: usageFailed || (series.error !== undefined && series.data === undefined),
          usageFailed,
          retry: () => {
            summary.reload();
            series.reload();
          },
        };
  const focused = focus === null ? undefined : localModels.find((model) => model.name === focus);
  const host = hostState.data;
  // Until the host answers, the memory filter is not known: the cards stay in their loading shape and there is no count.
  const catalogReady = catalog.data !== undefined && !hostState.loading;
  const catalogItems = catalogReady ? catalogItemsForHost(catalog.data?.items ?? [], host) : [];
  const chatCatalogItems = catalogItems.filter((item) => item.category !== 'systemone');
  const systemOneCatalogItems = catalogItems.filter((item) => item.category === 'systemone');
  const present = chatCatalogItems.filter(modelPresent).length;
  const systemOnePresent = systemOneCatalogItems.filter(modelPresent).length;
  const { chosen, choose } = useChosenBuilds();
  const activeCount = Object.keys(downloads.active).length;

  const setFocus = (name: string | null): void => {
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        if (name !== null) next.set('focus', name);
        else {
          next.delete('focus');
          if (elsewhere) next.set('on', 'this');
        }
        return next;
      },
      { replace: true },
    );
  };
  const unknownFocus = focus !== null && models.data !== undefined && focused === undefined;
  useEffect(() => {
    if (unknownFocus) setFocus(null);
  });

  const { reload: reloadCatalog } = catalog;
  const { reload: reloadUpdates } = updates;
  const { reload: reloadHost } = hostState;
  const onDeleted = (name: string): void => {
    if (focus === name) {
      deletedRef.current = true;
      setFocus(null);
    }
    models.patch((body) => withoutEntry(body, name));
    reloadCatalog();
    reloadUpdates();
    reloadHost();
  };

  const checkUpdates = (): void => {
    check.ask();
    reloadUpdates();
  };
  const dir = models.data?.dir ?? '';
  const home = useHomeDir();
  const settlingSlugs = catalogItems
    .flatMap((item) => item.builds)
    .filter((build) => {
      const props = downloads.downloadProps(build);
      return props.settling || props.updateSettling;
    })
    .map((build) => build.slug)
    .join('\n');
  const commands = useMemo((): AppCommand[] => {
    const list: AppCommand[] = [];
    for (const item of catalogItems) {
      for (const build of item.builds) {
        const props = downloads.downloadProps(build);
        if (props.job !== undefined || props.settling) continue;
        const model = item.builds.length > 1 ? `${item.label} (${build.id})` : item.label;
        const name = on === undefined ? model : `${model} on ${on.name}`;
        const run = (): Promise<void> => {
          choose(item.label, build.slug);
          return props.onInstall();
        };
        if (!build.present && !build.blockedByForeignDir && build.heldBy === null) {
          list.push({ id: `models:install:${build.slug}`, label: `Install ${name}`, group: 'Models', run });
        } else if (build.present && props.updateAvailable && !props.updateSettling) {
          list.push({ id: `models:update:${build.slug}`, label: `Update ${name}`, group: 'Models', run });
        }
      }
    }
    list.push({ id: 'models:check-updates', label: 'Check for updates', group: 'Models', run: checkUpdates });
    if (dir !== '') {
      list.push({
        id: 'models:copy-dir',
        label: 'Copy models directory path',
        group: 'Models',
        run: () =>
          void navigator.clipboard.writeText(dir).then(
            () => toast.success('Path copied', { description: tildePath(dir, home) }),
            () => toast.error('Failed to copy to clipboard'),
          ),
      });
    }
    return list;
  }, [
    catalog.data,
    hostState.data,
    hostState.loading,
    updates.data,
    updates.error,
    downloads.active,
    settlingSlugs,
    dir,
    home,
  ]);
  useCommands(commands);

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
  const loaded = elsewhere ? { value: '0', hint: `${engineOn} runs the models` } : loadedNow(live);
  const modelsLoading = models.loading;
  const modelsError = models.error !== undefined && models.data === undefined ? 'Failed to load models' : undefined;
  const usageTile =
    usageFailed || summary.error !== undefined
      ? { value: null, hint: 'usage unavailable' }
      : {
          value: `${formatCount(used)} of ${formatCount(localModels.length)}`,
          hint: used < localModels.length ? `${formatCount(localModels.length - used)} not used` : 'all in use',
        };

  const busy = models.refreshing || catalog.refreshing;
  useEffect(() => onLists({ busy, downloading: activeCount }), [onLists, busy, activeCount]);

  const answers = useHostAnswers();
  const trouble =
    on === undefined ? undefined : (models.error ?? catalog.error ?? hostState.error ?? downloads.downloadsError);
  const retryAll = (): void => {
    models.reload();
    catalog.reload();
    updates.reload();
    hostState.reload();
    downloads.reloadDownloads();
  };
  const answered = useRef(answers);
  useEffect(() => {
    const back = answers && !answered.current;
    answered.current = answers;
    if (back && trouble !== undefined) retryAll();
  });

  if (on !== undefined && errorReason(trouble) === 'host-too-old') {
    return (
      <EmptyState
        title={`Cannot manage the models on ${on.name}`}
        description={`Update Portato on ${on.name} to manage its models from here.`}
      />
    );
  }
  const missing = models.data === undefined ? models.error : catalog.data === undefined ? catalog.error : undefined;
  if (on !== undefined && missing !== undefined) {
    return (
      <EmptyState
        title={hostTroubleTitle(missing, on.name)}
        description={missing.message}
        action={
          <Button variant="secondary" size="sm" onClick={retryAll}>
            Try again
          </Button>
        }
      />
    );
  }

  return (
    <>
      <PageStack>
        <StatGroup label="Models summary">
          <StatTile
            label="Installed"
            value={models.data === undefined ? null : formatCount(localModels.length)}
            hint={companions.length > 0 ? `${formatCount(companions.length)} companion weights` : undefined}
            loading={modelsLoading}
            error={modelsError}
          />
          <StatTile
            label="On disk"
            value={models.data === undefined ? null : disk.value}
            unit={disk.unit}
            hint={diskHint}
            loading={modelsLoading}
            error={modelsError}
          />
          {on === undefined ? (
            <StatTile
              label="Used in 30 days"
              value={usageTile.value}
              hint={usageTile.hint}
              loading={modelsLoading || (summary.data === undefined && summary.error === undefined)}
            />
          ) : null}
          <StatTile label="Ready now" value={loaded.value} hint={loaded.hint} to="/engine" />
        </StatGroup>

        {on !== undefined && trouble !== undefined ? (
          <Alert tone="warning" title={hostTroubleTitle(trouble, on.name)}>
            <span className="grid justify-items-start gap-2">
              <span>{trouble.message}</span>
              <Button variant="secondary" size="sm" onClick={retryAll}>
                Try again
              </Button>
            </span>
          </Alert>
        ) : null}
        {on === undefined && models.error !== undefined && models.data !== undefined ? (
          <Alert tone="warning" title="Could not refresh the model list">
            <span className="grid justify-items-start gap-2">
              <span>{models.error.message}</span>
              <Button variant="secondary" size="sm" onClick={models.reload}>
                Try again
              </Button>
            </span>
          </Alert>
        ) : null}

        <LocalModels
          on={on?.name}
          data={models.data}
          loading={modelsLoading}
          error={models.data === undefined ? models.error : undefined}
          retry={models.reload}
          usage={view}
          live={live}
          focus={focus}
          onDeleted={onDeleted}
        />
      </PageStack>

      <div id="recommended-models" className="min-w-0">
        <PageSection
          title="Recommended models"
          description={
            on === undefined
              ? 'Curated checkpoints. Install downloads into the models directory.'
              : `Curated checkpoints. Install downloads to ${on.name}.`
          }
          actions={
            <span className="flex flex-wrap items-center justify-end gap-2">
              {catalogReady ? (
                <span className="text-body text-secondary tabular-nums">
                  {`${formatCount(present)} of ${formatCount(chatCatalogItems.length)} installed`}
                </span>
              ) : null}
              <Button
                type="button"
                variant="ghost"
                size="sm"
                loading={updates.refreshing || (updates.loading && check.note === null)}
                onClick={checkUpdates}
              >
                Check for updates
              </Button>
              {check.note !== null ? (
                <span className={check.note === 'error' ? 'text-body text-danger' : 'text-body text-secondary'}>
                  <SwapText text={check.note === 'ok' ? 'Checked just now' : 'Could not reach Hugging Face'} />
                </span>
              ) : null}
            </span>
          }
        >
          {on === undefined && catalog.error !== undefined ? (
            <Alert tone="danger" title="Could not load the recommended list">
              <span className="grid justify-items-start gap-2">
                <span>{catalog.error.message}</span>
                <Button variant="secondary" size="sm" onClick={catalog.reload}>
                  Try again
                </Button>
              </span>
            </Alert>
          ) : null}
          {!catalogReady ? (
            catalog.error !== undefined ? null : (
              <CatalogGrid>
                {[0, 1].map((index) => (
                  <CatalogCardPlaceholder key={index} />
                ))}
              </CatalogGrid>
            )
          ) : chatCatalogItems.length === 0 ? (
            <EmptyState
              title="Nothing to recommend yet"
              description="New models appear here when they are published."
            />
          ) : (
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
          )}
        </PageSection>
      </div>

      {systemOneCatalogItems.length > 0 || (!catalogReady && catalog.error === undefined) ? (
        <div id="system-one-models" className="min-w-0">
          <PageSection
            title="System One models"
            description="Clairic & CLEF checkpoints for structured extraction, forecasting, and calibrated decisions."
            actions={
              <span className="flex flex-wrap items-center justify-end gap-3">
                {catalogReady ? (
                  <span className="text-body text-secondary tabular-nums">
                    {`${formatCount(systemOnePresent)} of ${formatCount(systemOneCatalogItems.length)} installed`}
                  </span>
                ) : null}
                {on === undefined ? (
                  <Link className="link text-body" to="/system-one">
                    Open System One
                  </Link>
                ) : null}
              </span>
            }
          >
            <CatalogGrid>
              {catalogReady
                ? systemOneCatalogItems.map((item) => (
                    <CatalogEntryCard
                      key={item.label}
                      item={item}
                      downloads={downloads}
                      host={host}
                      chosen={chosen}
                      choose={choose}
                      systemOne={on === undefined}
                    />
                  ))
                : [0, 1].map((index) => <CatalogCardPlaceholder key={index} />)}
            </CatalogGrid>
          </PageSection>
        </div>
      ) : null}

      <ModelDrawer
        model={focused ?? null}
        usage={usage}
        catalog={catalog.data?.items ?? []}
        remoteRevisions={downloads.remoteRevisions}
        live={live}
        range={range}
        onClose={() => setFocus(null)}
        onDeleted={onDeleted}
        deletedRef={deletedRef}
      />
    </>
  );
}
