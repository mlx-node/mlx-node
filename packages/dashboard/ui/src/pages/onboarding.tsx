import { ArrowRight, ExternalLink } from 'lucide-react';
import { type ReactElement, type ReactNode, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { ChoiceCard } from '../components/arc-x/choice-card/choice-card';
import { LiveLabel } from '../components/arc-x/live-label/live-label';
import { ModelLogo, prettyModelName } from '../components/arc-x/model-badge/model-logos';
import { MuseCard, type MuseCardFigure } from '../components/arc-x/muse-card/muse-card';
import { Panel } from '../components/arc-x/panel/panel';
import { Steps } from '../components/arc-x/steps/steps';
import { Alert } from '../components/arc/alert/alert';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import { progressPercent, useDownloadProgress } from '../components/download-progress';
import { catalogItemsForHost, modelBlurb, modelPresent, onboardingBuild } from '../lib/catalog';
import { formatBytes } from '../lib/format';
import { storeText } from '../lib/gmail-view';
import {
  MUSE_BLURB,
  MUSE_GLIMMER,
  MUSE_SCORES,
  MUSE_SCORES_NOTE,
  museFigures,
  museFitsOnboarding,
} from '../lib/muse-glimmer';
import { dismissOnboarding } from '../lib/onboarding';
import type { CatalogBuildItem, CatalogItem, CatalogResponse, HostResponse, ModelsResponse } from '../lib/types';
import type { AsyncState } from '../lib/use-api';
import { WindowDragStrip } from '../shell/window-chrome';
import { catalogActionState, hostNote, hostWarning, locateName } from './models/catalog';
import type { ActiveJob, ModelDownloadError } from './models/use-model-downloads';

interface OnboardingProps {
  catalog: AsyncState<CatalogResponse>;
  models: AsyncState<ModelsResponse>;
  host: AsyncState<HostResponse>;
  /** The jobs this page follows, by folder. */
  active: Readonly<Record<string, ActiveJob>>;
  downloadError: ModelDownloadError | null;
  downloadsLoading: boolean;
  downloadsError: Error | undefined;
  reloadDownloads: () => void;
  /** The action of `build` of `entry`; `modelName` is what a Locate confirmation names. */
  renderDownload: (build: CatalogBuildItem, entry: CatalogItem, modelName: string) => ReactNode;
}

const STEPS = ['Choose a model', 'Download', 'Start a chat'] as const;

/** The folder of `build` is in the way of its install. */
function blocked(build: CatalogBuildItem): boolean {
  return build.blockedByForeignDir || build.heldBy !== null;
}

function availability(build: CatalogBuildItem): string {
  switch (catalogActionState(build, { job: undefined, updateAvailable: false })) {
    case 'held':
      return `Holds ${build.heldBy}`;
    case 'locked':
      return 'No access';
    case 'adopt':
      return 'Folder needs update';
    case 'cleanup':
      return 'Folder needs cleanup';
    case 'missing':
      return 'Files not found';
    case 'installed':
    case 'update':
      return 'Downloaded';
    default:
      return 'One-time download';
  }
}

interface MuseChoiceProps {
  item: CatalogItem;
  build: CatalogBuildItem;
  job: ActiveJob | undefined;
  host: HostResponse | undefined;
  selected: string | undefined;
  onChange: (label: string) => void;
}

/** Muse Glimmer 1.5 as the wide card; its mark fills with the download. */
function MuseChoice({ item, build, job, host, selected, onChange }: MuseChoiceProps): ReactElement {
  const percent = progressPercent(useDownloadProgress(job?.id, {}));
  const size = `${build.sizeGb} GB`;
  const warning = hostWarning(build, item.minMemoryGb ?? build.minMemoryGb, host);
  let first: MuseCardFigure;
  if (job !== undefined) first = { value: `${percent}%`, label: `of ${size}` };
  else if (build.present) first = { value: size, label: 'On disk' };
  else if (warning?.kind === 'disk') {
    first = { value: size, label: `Only ${formatBytes(warning.free)} free`, warning: true };
  } else {
    const open = catalogActionState(build, { job: undefined, updateAvailable: false }) === 'install';
    first = { value: size, label: open ? 'Download' : availability(build) };
  }
  return (
    <MuseCard
      name="first-model"
      value={item.label}
      checked={selected === item.label}
      disabled={blocked(build)}
      onChange={onChange}
      title={prettyModelName(item.label)}
      description={MUSE_BLURB}
      descriptionId={`description-${build.slug}`}
      badge={
        modelPresent(item) ? (
          <Badge tone="success" size="sm">
            {storeText('On {device}')}
          </Badge>
        ) : (
          <Badge tone="info" size="sm">
            For coding
          </Badge>
        )
      }
      fill={job === undefined ? 1 : percent / 100}
      figures={[first, ...museFigures(host?.platform)]}
      scores={MUSE_SCORES}
      scoresNote={MUSE_SCORES_NOTE}
      selected={selected}
    />
  );
}

export default function Onboarding({
  catalog,
  models,
  host: hostState,
  active,
  downloadError,
  downloadsLoading,
  downloadsError,
  reloadDownloads,
  renderDownload,
}: OnboardingProps): ReactElement {
  const navigate = useNavigate();
  const [selectedLabel, setSelectedLabel] = useState<string | null>(null);
  const host = hostState.data;
  const activeSlugs = Object.keys(active);
  const items = catalogItemsForHost(
    (catalog.data?.items ?? []).filter((item) => item.category !== 'systemone'),
    host,
  ).filter(
    (item) =>
      item.label !== MUSE_GLIMMER ||
      museFitsOnboarding(host) ||
      item.builds.some((build) => build.present || activeSlugs.includes(build.slug)),
  );
  const muse = items.find((item) => item.label === MUSE_GLIMMER);
  const museBuild = muse === undefined ? undefined : onboardingBuild(muse, activeSlugs);
  const activeLabel = items.find(
    (item) =>
      item.builds.some((build) => activeSlugs.includes(build.slug)) ||
      (item.draft !== undefined && activeSlugs.includes(item.draft.slug)),
  )?.label;
  const selected =
    items.find((item) => item.label === (activeLabel ?? selectedLabel)) ??
    items.find((item) => item.isDefault === true && !blocked(onboardingBuild(item, activeSlugs))) ??
    items.find((item) => !blocked(onboardingBuild(item, activeSlugs))) ??
    items[0];
  const selectedBuild = selected === undefined ? undefined : onboardingBuild(selected, activeSlugs);
  const downloading = activeLabel !== undefined;
  const ready = selected !== undefined && modelPresent(selected) && !downloading;
  const error = catalog.error ?? models.error ?? downloadsError;
  // A failed host reading only hides the entries with a memory floor; it is no reason to stop here.
  const loading = catalog.loading || models.loading || hostState.loading || downloadsLoading;
  const modelsDir = models.data?.dir;
  const canFinish =
    modelsDir !== undefined && modelsDir !== '' && !models.loading && !models.refreshing && models.error === undefined;

  useEffect(() => {
    if (activeLabel !== undefined) setSelectedLabel(activeLabel);
  }, [activeLabel]);

  const finish = (to: string): void => {
    // The root route checks dismissal for this library; leaving before its identity is known would reopen onboarding.
    if (!canFinish || modelsDir === undefined) return;
    dismissOnboarding(modelsDir);
    void navigate(to, { replace: true });
  };

  let section: ReactNode;
  if (error !== undefined) {
    section = (
      <Alert tone="danger" title="Could not load the model list">
        <span className="grid justify-items-start gap-2">
          <span>{error.message}</span>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => {
              catalog.reload();
              models.reload();
              hostState.reload();
              reloadDownloads();
            }}
          >
            Try again
          </Button>
        </span>
      </Alert>
    );
  } else if (loading) {
    section = (
      <div
        role="status"
        aria-label="Loading available models"
        className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,12.5rem),1fr))] gap-3"
      >
        {[0, 1, 2].map((index) => (
          <ChoiceCard
            key={index}
            loading
            name="first-model"
            value=""
            checked={false}
            onChange={() => {}}
            ariaLabel=""
            title=""
            description=""
          />
        ))}
      </div>
    );
  } else if (items.length === 0) {
    section = (
      <EmptyState
        title="No models available yet"
        description="You can explore the app and return to Models later."
        action={
          <Button variant="secondary" onClick={catalog.reload}>
            Refresh models
          </Button>
        }
      />
    );
  } else {
    section = (
      <fieldset disabled={downloading} className="m-0 grid min-w-0 gap-3 p-0">
        <legend className="sr-only">Choose your first model</legend>
        {muse !== undefined && museBuild !== undefined ? (
          <MuseChoice
            item={muse}
            build={museBuild}
            job={active[museBuild.slug]}
            host={host}
            selected={selected?.label}
            onChange={setSelectedLabel}
          />
        ) : null}
        <div className="grid min-w-0 grid-cols-[repeat(auto-fit,minmax(min(100%,12.5rem),1fr))] gap-3">
          {items
            .filter((item) => item !== muse)
            .map((item) => {
              const build = onboardingBuild(item, activeSlugs);
              const note = hostNote(build, item.minMemoryGb ?? build.minMemoryGb, host);
              return (
                <ChoiceCard
                  key={item.label}
                  name="first-model"
                  value={item.label}
                  checked={selected?.label === item.label}
                  disabled={blocked(build)}
                  onChange={setSelectedLabel}
                  ariaLabel={item.label}
                  describedBy={`description-${build.slug}`}
                  descriptionId={`description-${build.slug}`}
                  media={<ModelLogo model={item.label} className="size-7" />}
                  badge={
                    modelPresent(item) ? (
                      <Badge tone="success" size="sm">
                        {storeText('On {device}')}
                      </Badge>
                    ) : item.isDefault === true ? (
                      <Badge tone="info" size="sm">
                        Recommended
                      </Badge>
                    ) : undefined
                  }
                  title={prettyModelName(item.label)}
                  description={modelBlurb(item)}
                  meta={`~${build.sizeGb} GB · ${availability(build)}`}
                  warning={note ?? undefined}
                />
              );
            })}
        </div>
      </fieldset>
    );
  }

  const showDock = error === undefined && !loading && selected !== undefined && selectedBuild !== undefined;

  return (
    <div data-onboarding="" className="grid h-screen grid-rows-[40px_minmax(0,1fr)_auto] text-foreground">
      <WindowDragStrip />
      <main data-scroll-root="" className="min-h-0 overflow-y-auto">
        <div className="mx-auto grid w-full max-w-[880px] gap-6 px-4 pt-2 pb-8 md:px-6">
          <header className="flex items-center justify-between gap-3">
            <button
              type="button"
              disabled={!canFinish}
              onClick={() => finish('/')}
              aria-label="Portato home"
              className="cursor-pointer font-heading text-strong font-medium text-foreground disabled:cursor-default disabled:text-muted"
            >
              Portato
            </button>
            <Button variant="ghost" disabled={!canFinish} onClick={() => finish('/')}>
              {downloading ? 'Explore while downloading' : 'Set up later'}
              <ArrowRight size={16} aria-hidden="true" />
            </Button>
          </header>

          <div className="grid gap-2">
            <h1 className="m-0 font-heading text-hero font-normal text-foreground">Choose your first model</h1>
            <p className="m-0 text-body text-secondary">
              {storeText('Download one model to run on {device}. You can add more later.')}
            </p>
          </div>

          <Steps label="Getting started" steps={STEPS} current={ready ? 2 : downloading ? 1 : 0} />

          <div className="grid gap-3">
            {section}
            <p className="m-0 text-caption text-secondary">
              New to local models? Start with the recommended one. Download size is disk space; running a model needs
              additional memory.
            </p>
          </div>

          <p className="m-0 text-caption text-muted">
            {storeText('Models download from Hugging Face and run on {device}.')}
          </p>
        </div>
      </main>

      {showDock ? (
        <div className="px-4 pb-4 md:px-6">
          <div className="mx-auto w-full max-w-[880px]">
            <Panel ariaLabel="Selected model">
              <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
                <div className="grid min-w-[min(100%,16rem)] flex-1 gap-1" aria-live="polite">
                  {downloading ? (
                    <LiveLabel active as="p" className="m-0 text-caption text-secondary">
                      {selected.draft !== undefined &&
                      activeSlugs.includes(selected.draft.slug) &&
                      !activeSlugs.includes(selectedBuild.slug)
                        ? `Getting ${selected.draft.label}`
                        : 'Getting the model'}
                    </LiveLabel>
                  ) : (
                    <p className="m-0 text-caption text-secondary">{ready ? 'Model ready' : 'Your first model'}</p>
                  )}
                  <h2 className="m-0 text-heading font-medium text-foreground">{prettyModelName(selected.label)}</h2>
                  <p className="m-0 text-body text-secondary">
                    {ready
                      ? 'The model is ready.'
                      : downloading
                        ? 'Keep the app open. You can look around while it finishes.'
                        : `About ${selectedBuild.sizeGb} GB to download.`}
                  </p>
                  {!ready && !downloading && selected.draft?.autoInstall === true && !selected.draft.present ? (
                    <p className="m-0 text-caption text-secondary">
                      {`Includes ${selected.draft.label} (${selected.draft.sizeGb} GB) for faster replies.`}
                    </p>
                  ) : null}
                  {selected.builds.length > 1 ? (
                    <p className="m-0 text-caption text-secondary">
                      {`Build ${selectedBuild.id}. More builds are on the Models page.`}
                    </p>
                  ) : null}
                </div>
                <div className="grid w-[17.5rem] max-w-full shrink-0 justify-items-center gap-2">
                  {ready ? (
                    <>
                      <Button
                        variant="primary"
                        size="lg"
                        className="w-full"
                        disabled={!canFinish}
                        onClick={() => finish('/chat')}
                      >
                        Start a chat
                        <ArrowRight size={16} aria-hidden="true" />
                      </Button>
                      <Button variant="ghost" size="sm" disabled={!canFinish} onClick={() => finish('/')}>
                        Go to overview
                      </Button>
                    </>
                  ) : (
                    <>
                      <div className="w-full">
                        {renderDownload(selectedBuild, selected, locateName(selected, selectedBuild))}
                      </div>
                      {downloading ? null : (
                        <a
                          className="link inline-flex items-center gap-1 text-caption"
                          href={`https://huggingface.co/${selectedBuild.hfRepo}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          View model details
                          <ExternalLink size={12} aria-hidden="true" />
                        </a>
                      )}
                    </>
                  )}
                </div>
              </div>
              {downloadError?.slug === selectedBuild.slug ? (
                <div className="mt-3">
                  <Alert tone="danger" title="Download failed">
                    {downloadError.message} Please try again.
                  </Alert>
                </div>
              ) : null}
            </Panel>
          </div>
        </div>
      ) : null}
    </div>
  );
}
