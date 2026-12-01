import { catalog, disk, memory } from '@/data/portato-run';
import { INITIAL_PROGRESS } from '@dashboard/components/download-progress';
import type { CatalogBuildItem, CatalogItem } from '@dashboard/lib/types';
import { CatalogCardView } from '@dashboard/pages/models/catalog';
import type { CatalogDownloadProps } from '@dashboard/pages/models/use-model-downloads';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';
import { never, noop } from './still';

/** The sheet's smallest good width: the build rows and the size line hold on one line each. */
const MIN = 360;

/** A build's download state at rest: no job, no update, nothing refused. */
function download(item: CatalogBuildItem | NonNullable<CatalogItem['draft']>): CatalogDownloadProps {
  return {
    item: { heldBy: null, localAssetsRepo: null, localAssetsRevision: null, located: null, ...item },
    updateAvailable: false,
    settling: false,
    updateSettling: false,
    job: undefined,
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

/** Bento, models: the run's model in the catalog, as the Models page listed it. */
export function CatalogCard() {
  const first = catalog.builds[0];
  if (first === undefined) throw new Error('portato: the catalog entry has no build');
  const draft = catalog.draft;
  return (
    <Fit min={MIN}>
      <PortatoScope sheet path="/models">
        <CatalogCardView
          entry={catalog}
          chosen={first.slug}
          onChoose={noop}
          downloads={catalog.builds.map(download)}
          progress={INITIAL_PROGRESS}
          draft={draft === undefined ? undefined : { download: download(draft), progress: INITIAL_PROGRESS }}
          starting={[]}
          onStart={noop}
          host={{ totalMemBytes: memory.totalMemBytes, diskFreeBytes: disk.freeBytes }}
        />
      </PortatoScope>
    </Fit>
  );
}
