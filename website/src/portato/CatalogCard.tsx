import { catalog, disk, memory } from '@/data/portato-run';
import { INITIAL_PROGRESS, progressSummary, type ProgressState } from '@dashboard/components/download-progress';
import type { CatalogBuildItem, CatalogItem } from '@dashboard/lib/types';
import { CatalogCardView } from '@dashboard/pages/models/catalog';
import type { ActiveJob, CatalogDownloadProps } from '@dashboard/pages/models/use-model-downloads';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';
import { Stage } from './Stage';
import { never, noop } from './still';

/** The sheet's smallest good width: the build rows and the size line hold on one line each. */
const MIN = 360;

type Item = CatalogBuildItem | NonNullable<CatalogItem['draft']>;

/** A build's download state: at rest (no job, no update, nothing refused), or with the job that installs it. */
function download(item: Item, job?: ActiveJob): CatalogDownloadProps {
  return {
    item: { heldBy: null, localAssetsRepo: null, localAssetsRevision: null, located: null, ...item },
    updateAvailable: false,
    settling: false,
    updateSettling: false,
    job,
    refused: false,
    refusedSentence: undefined,
    onInstall: async () => {},
    onCleanup: async () => {},
    onConfirmStarted: noop,
    onPlanUpdate: never,
    onUpdateRefused: noop,
    onUpdateInPlace: async () => {},
    onPlanLocate: never,
    onLocate: async () => {},
    onRecheck: noop,
    onReplaceLocated: async () => {},
    onDone: noop,
    onError: noop,
    onCancelled: noop,
    onCancel: noop,
  } as CatalogDownloadProps;
}

/** The entry before its install: the same builds and draft model, none of them in the models folder yet. */
function notInstalled<T extends Item>(item: T): T {
  return { ...item, installed: false, present: false };
}

const JOB: ActiveJob = {
  id: 'install',
  kind: 'install',
  committing: false,
  cancelling: false,
  connection: 0,
  source: 'server',
  blocker: null,
};

interface CardProps {
  entry: CatalogItem;
  /** The job of the first build and its progress; without it the card is at rest. */
  job?: { job: ActiveJob; progress: ProgressState };
}

function Card({ entry, job }: CardProps) {
  const first = entry.builds[0];
  if (first === undefined) throw new Error('portato: the catalog entry has no build');
  const draft = entry.draft;
  const progress = job?.progress ?? INITIAL_PROGRESS;
  return (
    <Fit min={MIN}>
      <PortatoScope sheet path="/models">
        <CatalogCardView
          entry={entry}
          chosen={first.slug}
          onChoose={noop}
          downloads={entry.builds.map((build, at) => download(build, at === 0 ? job?.job : undefined))}
          progress={progress}
          draft={draft === undefined ? undefined : { download: download(draft), progress: INITIAL_PROGRESS }}
          starting={[]}
          onStart={noop}
          host={{ totalMemBytes: memory.totalMemBytes, diskFreeBytes: disk.freeBytes }}
        />
      </PortatoScope>
    </Fit>
  );
}

/** Seconds the picture's download takes. The real one takes minutes; the cell's text says it is sped up. */
const DOWNLOAD_SECONDS = 3.2;
const STEPS = 16;

/**
 * Bento, models: the run's model in the catalog, as the Models page listed it. The play shows the same entry being
 * installed: the card before the install, the card with its job (the bar and the app's own progress line, worked out
 * here for each step from the build's size), then the card as listed.
 */
export function CatalogCard() {
  const first = catalog.builds[0];
  if (first === undefined) throw new Error('portato: the catalog entry has no build');
  const before: CatalogItem = {
    ...catalog,
    builds: catalog.builds.map(notInstalled),
    draft: catalog.draft === undefined ? undefined : notInstalled(catalog.draft),
  };
  const totalBytes = first.sizeGb * 1e9;
  const running = (receivedBytes: number): ProgressState => ({
    ...INITIAL_PROGRESS,
    phase: 'running',
    totalBytes,
    receivedBytes,
  });
  const steps = Array.from({ length: STEPS + 1 }, (_, at) => {
    const state = running((totalBytes * at) / STEPS);
    return { pct: Math.round((at / STEPS) * 100), text: progressSummary(state, JOB) };
  });
  return (
    <Stage
      name="models"
      config={{
        leadSeconds: 0.7,
        seconds: DOWNLOAD_SECONDS,
        finishSeconds: 0.6,
        steps,
        finishing: progressSummary(running(totalBytes), { ...JOB, committing: true }),
      }}
      frames={{
        install: <Card entry={before} />,
        job: <Card entry={before} job={{ job: JOB, progress: running(0) }} />,
      }}
    >
      <Card entry={catalog} />
    </Stage>
  );
}
