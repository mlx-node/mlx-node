/** Pure helpers for catalog cards (Models) and the first-model choice (Onboarding). */

import type { CatalogBuildItem, CatalogItem, HostResponse } from './types';

const GIB = 2 ** 30;

/**
 * Whether `build` is eligible on this machine: its platform list matches `host.platform` (when set), any
 * `minMemoryGb` floor is met by `host.totalMemBytes`, and any non-darwin `minGpuMemoryGb` requirement is met by a
 * detected CUDA device (`host.gpu`). Fails closed when host or GPU capability info is absent for a gated build.
 */
export function buildOfferedOnHost(
  build: Pick<CatalogBuildItem, 'minMemoryGb' | 'minGpuMemoryGb' | 'unifiedCudaOnly'> & {
    platforms?: readonly string[];
  },
  host: HostResponse | undefined,
): boolean {
  if (build.platforms !== undefined) {
    if (host === undefined) return false;
    if (host.platform !== undefined && !build.platforms.includes(host.platform)) return false;
  }
  if (build.unifiedCudaOnly === true && !isUnifiedCudaHost(host)) return false;
  if (build.minMemoryGb !== undefined) {
    if (host === undefined || host.totalMemBytes < build.minMemoryGb * GIB) return false;
  }
  if (build.minGpuMemoryGb !== undefined) {
    if (host === undefined) return false;
    if (host.platform !== 'darwin') {
      return host.gpu?.backend === 'cuda' && host.gpu.totalMemoryBytes >= build.minGpuMemoryGb * GIB;
    }
  }
  return true;
}

/**
 * Whether the page offers `item` on this machine: not hidden, platform supported, memory floor met, and (when builds
 * are present) at least one build satisfies {@link buildOfferedOnHost}. An entry with a platform, memory, or GPU
 * requirement waits for the host reading.
 */
export function offeredOnHost(
  item: Pick<CatalogItem, 'hidden' | 'minMemoryGb' | 'platforms'> & {
    builds?: readonly (Pick<CatalogBuildItem, 'minMemoryGb' | 'minGpuMemoryGb' | 'unifiedCudaOnly'> & {
      platforms?: readonly string[];
    })[];
  },
  host: HostResponse | undefined,
): boolean {
  if (item.hidden === true) return false;
  if (item.platforms !== undefined) {
    if (host === undefined) return false;
    if (host.platform !== undefined && !item.platforms.includes(host.platform)) return false;
  }
  if (item.minMemoryGb !== undefined) {
    if (host === undefined || host.totalMemBytes < item.minMemoryGb * GIB) return false;
  }
  if (item.builds !== undefined) {
    return item.builds.some((build) => buildOfferedOnHost(build, host));
  }
  return true;
}

function isUnifiedCudaHost(host: HostResponse | undefined): boolean {
  return (
    host !== undefined &&
    host.platform !== 'darwin' &&
    host.gpu?.backend === 'cuda' &&
    host.gpu.isUnifiedMemory === true
  );
}

function retainedPresentSparkBuild(
  build: Pick<CatalogBuildItem, 'minMemoryGb' | 'unifiedCudaOnly' | 'present'> & {
    platforms?: readonly string[];
  },
  host: HostResponse | undefined,
): boolean {
  if (build.unifiedCudaOnly !== true || !build.present) return false;
  if (host === undefined || host.gpu !== undefined || host.platform === 'darwin') return false;
  if (build.platforms !== undefined && host.platform !== undefined && !build.platforms.includes(host.platform)) {
    return false;
  }
  if (build.minMemoryGb !== undefined && host.totalMemBytes < build.minMemoryGb * GIB) return false;
  return true;
}

/** The device memory is the CUDA device's on a CUDA host, else the physical RAM. */
function preferredByMemory(build: Pick<CatalogBuildItem, 'preferFromMemoryGb'>, host: HostResponse | undefined) {
  if (build.preferFromMemoryGb === undefined || host === undefined) return false;
  const gpu = host.platform === 'darwin' ? undefined : host.gpu;
  return (gpu?.backend === 'cuda' ? gpu.totalMemoryBytes : host.totalMemBytes) >= build.preferFromMemoryGb * GIB;
}

/**
 * `item` restricted to builds eligible on `host`, with the `preferFromMemoryGb` builds whose memory the host has at
 * the front, and before them the `preferOnUnifiedCuda` builds stably promoted to the front on
 * unified-memory CUDA hosts (e.g. DGX Spark / RTX Spark), or `undefined` when the entry is not offered on `host`.
 * Preserves object identity when every build qualifies in its original order.
 */
export function catalogItemForHost(item: CatalogItem, host: HostResponse | undefined): CatalogItem | undefined {
  if (!offeredOnHost({ hidden: item.hidden, minMemoryGb: item.minMemoryGb, platforms: item.platforms }, host)) {
    return undefined;
  }
  const offered = item.builds.filter(
    (build) => buildOfferedOnHost(build, host) || retainedPresentSparkBuild(build, host),
  );
  const preferred = offered.filter((build) => preferredByMemory(build, host));
  const eligible =
    preferred.length === 0 ? offered : [...preferred, ...offered.filter((build) => !preferred.includes(build))];
  if (eligible.length === 0) return undefined;
  const sparkOnly = eligible.filter((build) => build.unifiedCudaOnly === true);
  const builds = isUnifiedCudaHost(host)
    ? sparkOnly.length > 0
      ? [...sparkOnly, ...eligible.filter((build) => build.unifiedCudaOnly !== true && build.present)]
      : eligible.some((build) => build.preferOnUnifiedCuda === true)
        ? [
            ...eligible.filter((build) => build.preferOnUnifiedCuda === true),
            ...eligible.filter((build) => build.preferOnUnifiedCuda !== true),
          ]
        : eligible
    : eligible;
  const sameBuilds =
    builds.length === item.builds.length && builds.every((build, index) => build === item.builds[index]);
  return sameBuilds ? item : { ...item, builds };
}

/**
 * Filter `items` to entries and builds eligible on `host`, promoting the first offered non-systemone chat entry to
 * `isDefault: true` when the incoming catalog had a chat default that is not offered on `host` (e.g. a Mac below
 * the default model's RAM floor, a non-darwin host, or a failed `/host` lookup).
 */
export function catalogItemsForHost(items: readonly CatalogItem[], host: HostResponse | undefined): CatalogItem[] {
  const offered = items.flatMap((item) => {
    const filtered = catalogItemForHost(item, host);
    return filtered === undefined ? [] : [filtered];
  });
  const hadChatDefault = items.some((item) => item.category !== 'systemone' && item.isDefault === true);
  const hasOfferedChatDefault = offered.some((item) => item.category !== 'systemone' && item.isDefault === true);
  if (hadChatDefault && !hasOfferedChatDefault) {
    const fallbackIndex = offered.findIndex((item) => item.category !== 'systemone');
    if (fallbackIndex !== -1) {
      offered[fallbackIndex] = { ...offered[fallbackIndex]!, isDefault: true };
    }
  }
  return offered;
}

/** The build that installs to the folder `slug`, from any entry. */
export function catalogBuildAt(items: readonly CatalogItem[], slug: string): CatalogBuildItem | undefined {
  for (const item of items) {
    const build = item.builds.find((candidate) => candidate.slug === slug);
    if (build !== undefined) return build;
  }
  return undefined;
}

/** A model counts as on this Mac when at least one of its builds is on disk. */
export function modelPresent(item: Pick<CatalogItem, 'builds'>): boolean {
  return item.builds.some((build) => build.present);
}

/** The build Onboarding stands a model for: the one with a job, else the first on disk, else the first. */
export function onboardingBuild(item: Pick<CatalogItem, 'builds'>, activeSlugs: readonly string[]): CatalogBuildItem {
  return (
    item.builds.find((build) => activeSlugs.includes(build.slug)) ??
    item.builds.find((build) => build.present) ??
    item.builds[0]
  );
}

/**
 * The build a catalog card shows: the one the user chose on this page visit, else the one with a job, else the first
 * on disk, else the first. `chosen` maps an entry label to a build folder.
 */
export function shownBuild(
  item: Pick<CatalogItem, 'label' | 'builds'>,
  chosen: Readonly<Record<string, string>>,
  active: Readonly<Record<string, unknown>>,
): CatalogBuildItem {
  const picked = Object.hasOwn(chosen, item.label)
    ? item.builds.find((build) => build.slug === chosen[item.label])
    : undefined;
  return picked ?? onboardingBuild(item, Object.keys(active));
}

/** One plain sentence about a catalog model. */
export function modelBlurb(item: Pick<CatalogItem, 'label' | 'description' | 'isDefault'>): string {
  if (item.isDefault === true) return 'Our recommended starting point for working with tools.';
  return item.description;
}

/**
 * Whether an installed catalog build has newer bytes upstream.
 *
 * Gated on `installed`, never `present`: only a dashboard-owned install at the
 * canonical slug carries a revision to compare AND can actually be re-installed.
 * A `null` on either side means staleness is unknowable, never "up to date".
 */
export function hasUpdate(
  item: Pick<
    CatalogBuildItem,
    | 'hfRepo'
    | 'installed'
    | 'localRevision'
    | 'assetsRepo'
    | 'localAssetsRepo'
    | 'localAssetsRevision'
    | 'lacksNamedFile'
  >,
  remoteRevisions: ReadonlyMap<string, string | null>,
): boolean {
  if (!item.installed || item.localRevision === null) return false;
  // Without the badge the Installed button stays disabled and no job ever adds the named file.
  if (item.lacksNamedFile === true) return true;
  const remoteRevision = remoteRevisions.get(item.hfRepo) ?? null;
  if (remoteRevision !== null && remoteRevision !== item.localRevision) return true;
  // The catalog's CURRENT assets repo participates too: when the entry
  // switches sources the marker still names the old one — which the sweep
  // never probes — so the lookup below returns null and the badge could
  // never appear; a changed source is an update on its own (the job re-plans
  // sidecars from it). A marker with no recorded source gets the same
  // verdict: the entry prescribes sidecars the install lacks. The reverse —
  // a catalog that dropped its assetsRepo — adds no verdict of its own: the
  // entry prescribes no sidecars for a job to apply.
  if (item.assetsRepo !== undefined && item.assetsRepo !== item.localAssetsRepo) return true;
  // The tokenizer sidecars come from a second repo that moves on its own
  // revision; a fix there repairs nothing unless the badge appears, because
  // the Installed button is otherwise disabled and no job ever runs.
  if (item.localAssetsRepo === null || item.localAssetsRevision === null) return false;
  const remoteAssets = remoteRevisions.get(item.localAssetsRepo) ?? null;
  return remoteAssets !== null && remoteAssets !== item.localAssetsRevision;
}
