/**
 * Where the Models page reads its lists: this device, or the paired Portato host whose engine it uses. The host's
 * answers hold no path of its disk, so what names one is empty here.
 */

import { useCallback, useMemo } from 'react';

import {
  activeHostName,
  type ManagedCatalogResponse,
  type ManagedCatalogUpdatesResponse,
  type ManagedHostInfo,
  type ManagedModelsResponse,
  type RemoteState,
} from '../../lib/remote';
import { hostApiPath } from '../../lib/remote-engine';
import type {
  CatalogBlocker,
  CatalogResponse,
  CatalogUpdatesResponse,
  HostResponse,
  ModelsResponse,
} from '../../lib/types';
import { type AsyncState, useJson } from '../../lib/use-api';

export interface ManagedHost {
  id: string;
  name: string;
}

/** The host whose models this device can manage: the Portato host of the Remote Engine. */
export function managedHostOf(remote: RemoteState | null): ManagedHost | undefined {
  if (remote === null || remote.active.mode !== 'remote-engine') return undefined;
  const id = remote.active.hostId;
  if (id === null || remote.savedHosts.find((host) => host.hostId === id)?.kind === 'mlx-serve') return undefined;
  return { id, name: activeHostName(remote) };
}

/** The route of `path` (`/downloads`) on `on`, or on this device. */
export function sourcePath(on: ManagedHost | undefined, path: string): string {
  return on === undefined ? path : hostApiPath(on.id, path.slice(1));
}

function toModels(raw: ModelsResponse | ManagedModelsResponse): ModelsResponse {
  return {
    dir: '',
    ...raw,
    models: raw.models.map((model) => ({
      path: '',
      ...model,
      located: model.located === null ? null : { from: '', ...model.located },
    })),
    companions: raw.companions?.map((companion) => ({ path: '', ...companion })),
  };
}

function toBlocker(
  raw: CatalogBlocker | ManagedCatalogResponse['items'][number]['builds'][number]['blocker'],
): CatalogBlocker | null {
  return raw === null ? null : { names: [], linkTarget: null, ...raw };
}

function toCatalog(raw: CatalogResponse | ManagedCatalogResponse): CatalogResponse {
  return {
    items: raw.items.map(({ draft, ...item }) => ({
      ...item,
      builds: item.builds.map((build) => ({
        ...build,
        blocker: toBlocker(build.blocker),
        located: build.located === null ? null : { from: '', ...build.located },
      })),
      ...(draft === undefined ? {} : { draft: { ...draft, blocker: toBlocker(draft.blocker) } }),
    })),
  };
}

/** `useJson` with its body mapped once per body, so a refetched body is a new object and an unchanged one is not. */
function useMapped<R, T extends R>(path: string, map: (raw: R) => T): AsyncState<T> {
  const state = useJson<R>(path);
  const { data: raw, patch: patchRaw } = state;
  const data = useMemo(() => (raw === undefined ? undefined : map(raw)), [raw, map]);
  const patch = useCallback((change: (body: T) => T) => patchRaw((body) => change(map(body))), [patchRaw, map]);
  return { ...state, data, patch };
}

export interface ModelsSource {
  models: AsyncState<ModelsResponse>;
  catalog: AsyncState<CatalogResponse>;
  host: AsyncState<HostResponse>;
  updates: AsyncState<CatalogUpdatesResponse>;
}

/** The four lists of one source. Mount it anew for another source. */
export function useModelsSource(on: ManagedHost | undefined): ModelsSource {
  // Declared before `/models`: both are worker routes, and the walk of every model folder behind `/models` is slow.
  const catalog = useMapped<CatalogResponse | ManagedCatalogResponse, CatalogResponse>(
    sourcePath(on, '/catalog'),
    toCatalog,
  );
  const host = useJson<HostResponse | ManagedHostInfo>(sourcePath(on, '/host'));
  const models = useMapped<ModelsResponse | ManagedModelsResponse, ModelsResponse>(sourcePath(on, '/models'), toModels);
  // A separate request on purpose: it dials Hugging Face and may fail; a failure only means no update badge.
  const updates = useJson<CatalogUpdatesResponse | ManagedCatalogUpdatesResponse>(sourcePath(on, '/catalog/updates'));
  return { models, catalog, host, updates };
}
