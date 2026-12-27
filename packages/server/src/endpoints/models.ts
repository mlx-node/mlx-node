/** GET /v1/models endpoint. */

import type { ServerResponse } from 'node:http';

import { sendError, sendInternalError } from '../errors.js';
import type { PublicModelEntry } from '../handler.js';
import { autoCompactLimit, autoCompactPercent, type AutoCompactLimits } from '../host/auto-compact.js';
import { reasoningEffortsFor, type CheckpointEffortOption } from '../host/thinking-levels.js';
import type { IdleSweeper } from '../idle-sweeper.js';
import type { ModelWorkCoordinator } from '../model-work-coordinator.js';
import type { ModelRegistry } from '../registry.js';
import { stringifyStrictJson } from '../strict-json.js';

/**
 * With `thinkingLevels`, a row that names a family with levels lists them as `reasoningEfforts`. A row whose base model
 * has one of the `limits` names the threshold that holds it, when its window needs one.
 */
export function handleListModels(
  res: ServerResponse,
  registry: ModelRegistry,
  listModels?: () => PublicModelEntry[],
  thinkingLevels = false,
  limits: AutoCompactLimits = {},
): void {
  const listed = listedRows(registry, listModels);
  const leveled = thinkingLevels ? listed.map(withReasoningEfforts) : listed;
  const models = leveled.map((entry) => withAutoCompact(entry, limits));
  const body = {
    object: 'list',
    data: models,
    models: models.map((model) => ({ name: model.id, description: 'Local MLX model', release_date: '' })),
  };
  res.writeHead(200, { 'Content-Type': 'application/json' });
  res.end(stringifyStrictJson(body));
}

function listedRows(
  registry: ModelRegistry,
  listModels?: () => PublicModelEntry[],
): Array<{
  id: string;
  base?: string;
  model_family?: string;
  context_window?: number;
  reasoning_efforts?: readonly CheckpointEffortOption[];
}> {
  return listModels ? listModels() : registry.list();
}

function withAutoCompact<T extends { base?: string; context_window?: number }>(entry: T, limits: AutoCompactLimits): T {
  const tokens = entry.base === undefined ? null : autoCompactLimit(limits, entry.base);
  const percent =
    tokens === null || entry.context_window === undefined ? null : autoCompactPercent(tokens, entry.context_window);
  return percent === null ? entry : { ...entry, auto_compact_threshold_percent: percent };
}

function withReasoningEfforts<
  T extends { model_family?: string; reasoning_efforts?: readonly CheckpointEffortOption[] },
>(entry: T): T {
  const efforts =
    entry.model_family === undefined ? undefined : reasoningEffortsFor(entry.model_family, entry.reasoning_efforts);
  return efforts === undefined ? entry : { ...entry, reasoningEfforts: efforts };
}

/** The family of a name's `/v1/models` row: what a server with `thinkingLevels` maps its levels through. */
export function listedFamily(
  name: string,
  registry: ModelRegistry,
  listModels?: () => PublicModelEntry[],
): string | undefined {
  return listedRows(registry, listModels).find((entry) => entry.id === name)?.model_family;
}

/**
 * The checkpoint `reasoning_efforts` of a name's `/v1/models` row: lets pre-load
 * thinking-level normalization and quarantine fingerprinting distinguish checkpoints
 * within a shared family (e.g. Muse-Glimmer 1.5 vs 1.0) before the model loads.
 */
export function listedReasoningEfforts(
  name: string,
  registry: ModelRegistry,
  listModels?: () => PublicModelEntry[],
): readonly CheckpointEffortOption[] | undefined {
  return listedRows(registry, listModels).find((entry) => entry.id === name)?.reasoning_efforts;
}

/**
 * POST /v1/models/refresh: the host reads the models folder again and answers how many models it lists. A scan that
 * could not read the folder changes nothing and answers 500.
 */
export async function handleRefreshModels(
  res: ServerResponse,
  refreshModels: () => Promise<void>,
  registry: ModelRegistry,
  listModels?: () => PublicModelEntry[],
): Promise<void> {
  try {
    await refreshModels();
  } catch (error) {
    // The error names the folder, and a client can be on another device.
    console.error('[mlx] the models folder was not read again:', error);
    sendInternalError(res, 'The models folder could not be read.');
    return;
  }
  res.writeHead(200, { 'Content-Type': 'application/json' });
  res.end(stringifyStrictJson({ models: listedRows(registry, listModels).length }));
}

/**
 * POST /v1/models/unload: drops the resident chat models and their aliases. The selection is kept, so the next
 * request loads it again. Never waits: an answer (from its dispatch lease on), a load or a queued load is a 409.
 */
export async function handleUnloadModels(
  res: ServerResponse,
  unloadModels: () => Promise<string[]>,
  registry: ModelRegistry,
  coordinator: ModelWorkCoordinator,
  idleSweeper: IdleSweeper | null | undefined,
): Promise<void> {
  if (registry.dispatchLeaseCount > 0 || coordinator.readerCount > 0 || coordinator.writerActive) {
    sendError(res, 409, 'conflict_error', 'The engine is busy: an answer or a model load is running.');
    return;
  }
  const run = (): Promise<string[]> => coordinator.withWeightRelease(unloadModels);
  // Leaving the bracket arms the idle sweeper, which clears the MLX cache after its usual delay.
  const unloaded = idleSweeper ? await idleSweeper.withSuspendedDrains(run) : await run();
  res.writeHead(200, { 'Content-Type': 'application/json' });
  res.end(stringifyStrictJson({ unloaded }));
}
