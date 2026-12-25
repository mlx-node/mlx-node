import { constants, existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { readdir, copyFile, rm } from 'node:fs/promises';
import { homedir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

import { downloadFile, listFiles, downloadFileToCacheDir, modelInfo, type ListFileEntry } from '@huggingface/hub';
// Leaf subpath on purpose: `@mlx-node/server/host` would dlopen the native
// addon, and downloading a model must work before any of that is needed.
import { parseMuseTargetGeometryFromConfig, type MuseDFlashTargetGeometry } from '@mlx-node/lm/gguf-metadata';
import { collectNemoChonkSplitShardGroups, isGgufCompanionName, isGgufDraftName } from '@mlx-node/lm/model-discovery';
import { resolveModelsDir } from '@mlx-node/server/host/paths';
import { ttsComponents } from '@mlx-node/tts/catalog';

import { ensureDir, formatBytes } from '../utils.js';
import { checkGgufTargets } from './download-gguf-check.js';
import { markCompletionPartial, readCompletion, writeCompletion, type DownloadCompletion } from './download-marker.js';
import {
  ASSET_SIDECAR_CANDIDATES,
  CORE_FILES,
  findGgufDraftConflicts,
  findMissingUnindexedSplitShards,
  findPostDownloadGgufDraftConflicts,
  ggufLoadEntries,
  ggufNextSteps,
  globSetLacksDraft,
  globSetLacksProjector,
  globToRegex,
  hasCertifiedLocalAlignmentTokenizer,
  hasIndexPrecedenceConfig,
  hasModelConfig,
  isAlignmentTokenizerPath,
  isCompatTokenizerPath,
  isDefaultModelDownloadPath,
  isGgufRepoComplete,
  isGlobMatchedSetComplete,
  isGlobVariantPresent,
  isLoadableWeightFile,
  isLocalCopyComplete,
  isModelAlreadyDownloaded,
  isNemoChonkConfig,
  isNonEmptyRegularFile,
  isPathOccupiedSync,
  isRetriableFetchError,
  isValidAlignmentTokenizerJson,
  isValidTekkenJson,
  listExistingGgufDrafts,
  listExistingGgufTargetsForDrafts,
  matchesAnyGlob,
  parseSafetensorsIndexShards,
  pickAssetSidecars,
  planGgufDrafts,
  planGgufProjectors,
  prefersSafetensorsIndexOverSingleFile,
  readJsonConfigObjectSync,
  readSafetensorsIndexShards,
  requiresTekkenTokenizer,
  shouldIncludeTiktokenModel,
  withRetries,
  type GgufDraftConflict,
  type GgufDraftPlan,
  type GgufLoadEntry,
  type GgufProjectorPlan,
} from './download-model-helpers.js';
import {
  assertCompletionRepoCompatible,
  buildMarkerFiles,
  canShortCircuitFullRun,
  computeLegacyWeightPruneList,
  computePruneList,
  fileUpToDate,
  isCompletionCurrent,
  markerRevisionToClaim,
  sameRepoCompletion,
} from './download-sync.js';
import { resolveHuggingFaceToken, setToken } from './hf-token.js';

export {
  checkGgufTargets,
  findGgufDraftConflicts,
  findIncompleteOnDiskReason,
  findPostDownloadGgufDraftConflicts,
  ggufLoadEntries,
  ggufNextSteps,
  hasModelConfig,
  isDefaultModelDownloadPath,
  isGgufRepoComplete,
  isGlobMatchedSetComplete,
  isGlobVariantPresent,
  isLocalCopyComplete,
  isModelAlreadyDownloaded,
  isRetriableFetchError,
  listExistingGgufDrafts,
  listExistingGgufTargetsForDrafts,
  pickAssetSidecars,
  planGgufDrafts,
  planGgufProjectors,
  shouldIncludeTiktokenModel,
  withRetries,
  type GgufDraftConflict,
  type GgufDraftPlan,
  type GgufLoadEntry,
  type GgufProjectorPlan,
};

const DEFAULT_CACHE_DIR = join(homedir(), '.cache', 'huggingface');

const DEFAULT_MODEL = 'Qwen/Qwen3-0.6B';

function printHelp(): void {
  console.log(`
Download a model from HuggingFace

Usage:
  mlx download model [options]

Options:
  -m, --model <name>      HuggingFace model name (default: ${DEFAULT_MODEL})
  -o, --output <dir>      Output directory (default: ~/.mlx-node/models/<model-slug>;
                          honors MLX_MODELS_DIR env and ~/.mlx-node/config.json modelsDir)
  -g, --glob <pattern>    Filter files by glob pattern (can be repeated)
  --assets-repo <repo>    Base-model repo to fetch tokenizer/config sidecar
                          files from after the download. GGUF quantization
                          repos ship weights only; without an official
                          tokenizer the runtime extracts the embedded one,
                          which strips the tool-call wrapper on decode.
  --complete              The selection IS the complete prescribed model (a
                          catalog install): write the completion marker as a
                          full-model record. Without it a --glob run is
                          recorded as partial, which the dashboard never
                          treats as installed and never offers updates for.
  --force                 Re-sync against upstream even if the local copy
                          looks up to date (changed files re-download,
                          unchanged files are skipped by content hash)
  --cache-dir <dir>       HuggingFace cache directory (default: ~/.cache/huggingface)
  -h, --help              Show this help message
  --set-token             Set HuggingFace token

Glob Filtering:
  Use --glob to download only specific files from a repo. This is especially
  useful for GGUF repos that contain many quantization variants. Patterns use
  simple wildcard matching (* matches any characters).

  Multiple --glob flags can be combined; a file is included if it matches ANY
  of the patterns.

  A selected GGUF weight whose loader takes a vision projector (Qwen3.5 and
  Qwen3.8 dense, Qwen3.8-Flash-Next, Hy4-flash, Gemma 4, Inkling 2) also
  brings the one mmproj-*.gguf in its repo folder (or parent folder for
  Qwen3.8-Flash-Next and Hy4-flash) that the loader pairs with it (BF16
  first), unless the globs already select a projector there. Without one the
  model loads text-only.

  A selected Muse-Glimmer GGUF weight also brings its highest-priority DFlash
  draft companion (dflash-*.gguf from the weight's folder, dflash/, or draft/,
  NVFP4 first) unless the globs already select a draft there.

Examples:
  mlx download model
  mlx download model --model Qwen/Qwen3-1.7B --output ~/.mlx-node/models/qwen3-1.7b

  # Download only the BF16 GGUF variant
  mlx download model -m unsloth/Qwen3.5-9B-GGUF -g "*BF16*"

  # Download only Q4_K_M and Q8_0 variants
  mlx download model -m unsloth/Qwen3.5-9B-GGUF -g "*Q4_K_M*" -g "*Q8_0*"

  # Download all .gguf files (skip everything else)
  mlx download model -m unsloth/Qwen3.5-9B-GGUF -g "*.gguf"

  # One Unsloth Dynamic variant plus the base-model tokenizer sidecars that
  # every GGUF quantization repo lacks (required for correct tool calling):
  mlx download model -m unsloth/Qwen3.8-27B-GGUF -g "*UD-Q4_K_XL*" \\
    --assets-repo Qwen/Qwen3.8-27B
`);
}

/**
 * List the repo's files, retrying a transient listing failure.
 *
 * Retried as a WHOLE call: every accumulator below is local to one invocation,
 * so a second attempt starts from an empty set rather than appending to a
 * half-walked one. `listFiles` is paginated, so a 5xx can land part-way through
 * a large repo's walk.
 */
async function getModelFiles(
  modelName: string,
  accessToken?: string,
  globPatterns?: string[],
  revision?: string,
  previouslyTrackedPaths?: string[],
) {
  return withRetries(`listing ${modelName}`, () =>
    listModelFilesOnce(modelName, accessToken, globPatterns, revision, previouslyTrackedPaths),
  );
}

async function listModelFilesOnce(
  modelName: string,
  accessToken?: string,
  globPatterns?: string[],
  revision?: string,
  previouslyTrackedPaths?: string[],
) {
  let totalSize = 0;
  const filesToDownload: ListFileEntry[] = [];
  const allFiles: ListFileEntry[] = [];
  let components: readonly string[] = [];

  // Compile glob patterns if provided
  const globs = globPatterns?.map(globToRegex);
  const tracked = new Set(previouslyTrackedPaths);

  for await (const file of listFiles({
    repo: { type: 'model', name: modelName },
    accessToken,
    revision,
    recursive: true,
  })) {
    if (file.type === 'directory') continue;
    allFiles.push(file);

    if (globs) {
      // When glob patterns are active, include files that match the pattern
      // OR are essential metadata files (config, tokenizer)
      const basename = file.path.split('/').pop() || file.path;
      if (matchesAnyGlob(basename, globs) || matchesAnyGlob(file.path, globs)) {
        filesToDownload.push(file);
        if (file.size) totalSize += file.size;
      } else if (CORE_FILES.includes(file.path)) {
        // Always include core config/tokenizer files
        filesToDownload.push(file);
        if (file.size) totalSize += file.size;
      }
    } else {
      // The recursive listing supplies complete remote truth for nested marker
      // entries, but a fresh full run retains the historical root-only
      // selection (some repos carry another full checkpoint under original/).
      // Nested files already tracked by a dashboard/CLI marker are included so
      // a full sync verifies them before advancing the revision.
      if (isDefaultModelDownloadPath(file.path, tracked)) {
        filesToDownload.push(file);
        if (file.size) {
          totalSize += file.size;
        }
      }
    }
  }

  if (
    shouldIncludeTiktokenModel(allFiles.map((file) => file.path)) &&
    !filesToDownload.some((file) => file.path === 'tiktoken.model')
  ) {
    const tiktoken = allFiles.find((file) => file.path === 'tiktoken.model');
    if (tiktoken !== undefined) {
      filesToDownload.push(tiktoken);
      if (tiktoken.size) totalSize += tiktoken.size;
    }
  }

  // Composite models declare mandatory components in their family metadata.
  // Read config and all component assets at the SAME revision as root weights.
  let remoteConfig: unknown;
  if (allFiles.some((file) => file.path === 'config.json')) {
    const blob = await downloadFile({
      repo: { type: 'model', name: modelName },
      path: 'config.json',
      accessToken,
      revision,
    });
    if (!blob) throw new Error('Repository config disappeared while listing model assets');
    remoteConfig = JSON.parse(await blob.text());
    components = ttsComponents(remoteConfig as { model_type?: unknown });
    if (components.length && !revision)
      throw new Error(
        'Composite models require an immutable revision; retry when the repository revision can be resolved',
      );
    for (const component of components) {
      const prefix = `${component}/`;
      const assets = allFiles.filter(
        (file) => file.path.startsWith(prefix) && isDefaultModelDownloadPath(file.path.slice(prefix.length), new Set()),
      );
      if (
        !assets.some((file) => file.path === `${prefix}config.json`) ||
        !assets.some((file) => file.path.endsWith('.safetensors'))
      )
        throw new Error(`Required model component ${component} is incomplete`);
      const selected = new Set(filesToDownload.map((file) => file.path));
      for (const file of assets)
        if (!selected.has(file.path)) {
          filesToDownload.push(file);
          totalSize += file.size ?? 0;
        }
    }
  }
  return { totalSize, filesToDownload, allFiles, components, remoteConfig };
}

/**
 * The current commit sha of the repo's `main`, or `null` when it cannot be
 * resolved (offline, missing auth on a gated repo, API change). `null` makes
 * the caller fall back to the legacy local-only behavior — the update check
 * must never make the command less capable than it was without it.
 */
async function resolveRemoteRevision(modelName: string, accessToken?: string): Promise<string | null> {
  try {
    const info = await withRetries(`resolving latest revision of ${modelName}`, () =>
      modelInfo({ name: modelName, additionalFields: ['sha'], accessToken }),
    );
    const sha: unknown = (info as { sha?: unknown }).sha;
    return typeof sha === 'string' && /^[0-9a-f]{40}$/i.test(sha) ? sha : null;
  } catch {
    return null;
  }
}

/** Best-effort remote fetch of a Muse-Glimmer `config.json` to derive DFlash target geometry; returns `null` on error. */
async function fetchRemoteMuseTargetGeometry(
  repoName: string,
  accessToken: string | undefined,
  revision: string | undefined,
): Promise<MuseDFlashTargetGeometry | null> {
  try {
    const blob = await downloadFile({
      repo: { type: 'model', name: repoName },
      path: 'config.json',
      accessToken,
      revision,
    });
    if (!blob) return null;
    return parseMuseTargetGeometryFromConfig(JSON.parse(await blob.text()));
  } catch {
    return null;
  }
}

const SAFETENSORS_INDEX_FILES = ['consolidated.safetensors.index.json', 'model.safetensors.index.json'] as const;

/** Best-effort remote fetch of a safetensors shard index; returns `null` when unavailable or unparseable. */
async function fetchRemoteIndexShards(
  modelName: string,
  indexFileName: string,
  accessToken: string | undefined,
  revision: string | undefined,
): Promise<string[] | null> {
  try {
    const blob = await downloadFile({
      repo: { type: 'model', name: modelName },
      path: indexFileName,
      accessToken,
      revision,
    });
    if (!blob) return null;
    return parseSafetensorsIndexShards(await blob.text());
  } catch {
    return null;
  }
}

/**
 * Check unindexed numbered safetensors split shard groups (e.g.
 * `consolidated-00001-of-00002.safetensors`, `model-00001-of-00002.safetensors`)
 * when no active shard index, single primary safetensors weight, or
 * non-safetensors primary weight survives.
 *
 * Requires every shard `1..=total` in every surviving group, and when no
 * numbered shard group survives at all, also inspects pre-sync/upstream
 * manifests (`manifestCandidates`) so pruning or filtering out every shard of a
 * primary numbered group cannot be bypassed by an auxiliary `.safetensors` file
 * (such as `adapter_model.safetensors`) without a complete replacement primary
 * layout.
 */
function findMissingUnindexedPrimaryReason(opts: {
  activeSurviving: readonly string[];
  manifestCandidates: readonly string[];
  isShardAvailable: (shard: string) => boolean;
  needsTekken: boolean;
}): string | null {
  const { activeSurviving, manifestCandidates, isShardAvailable, needsTekken } = opts;
  const missingUnindexedShards = findMissingUnindexedSplitShards(activeSurviving, isShardAvailable);
  if (missingUnindexedShards.length > 0) {
    return `required shard(s) of unindexed shard set: ${missingUnindexedShards.join(', ')}`;
  }
  const survivingGroups = collectNemoChonkSplitShardGroups(activeSurviving);
  if (survivingGroups.length === 0) {
    const missingManifestShards = findMissingUnindexedSplitShards(manifestCandidates, isShardAvailable);
    if (missingManifestShards.length > 0) {
      return `required shard(s) of unindexed shard set: ${missingManifestShards.join(', ')}`;
    }
    if (needsTekken) {
      return 'primary safetensors weights';
    }
  }
  return null;
}

/**
 * Whether `candidates` holds a standalone single weight file for `indexFileName`
 * that is NOT merely one member of a multi-shard `indexShards` manifest.
 */
function hasStandaloneSingleWeight(
  indexFileName: (typeof SAFETENSORS_INDEX_FILES)[number],
  candidates: {
    hasModel: boolean;
    hasWeights: boolean;
    hasConsolidated: boolean;
  },
  indexShards: readonly string[] | null,
): boolean {
  const isMultiShardMember = (name: string): boolean =>
    indexShards !== null && indexShards.length > 1 && indexShards.includes(name);
  if (indexFileName === 'model.safetensors.index.json') {
    return (
      (candidates.hasModel && !isMultiShardMember('model.safetensors')) ||
      (candidates.hasWeights && !isMultiShardMember('weights.safetensors'))
    );
  }
  return candidates.hasConsolidated && !isMultiShardMember('consolidated.safetensors');
}

/**
 * Inspect whether a planned surviving manifest (`surviving`) omits a required
 * config, NemoChonk `tekken.json`, weight, or indexed shard BEFORE any file is
 * downloaded or pruned. Returns a human-readable missing-component reason, or
 * `null` when the manifest looks loadable.
 */
async function findIncompletePreflightReason(opts: {
  outputDir: string;
  modelName: string;
  accessToken: string | undefined;
  revision: string | undefined;
  surviving: readonly string[];
  pruneList: readonly string[];
  allRemotePaths: readonly string[];
  remoteConfig: unknown;
  isGlobRun: boolean;
  isComplete: boolean;
}): Promise<string | null> {
  const { surviving, pruneList, allRemotePaths, outputDir, remoteConfig, isGlobRun, isComplete } = opts;
  if (!hasModelConfig(surviving)) return 'config.json (or params.json + tekken.json)';
  if (!surviving.some(isLoadableWeightFile)) return 'model weights';

  const pruneSet = new Set(pruneList);
  const activeSurviving = surviving.filter((file) => !pruneSet.has(file));
  const activeSurvivingSet = new Set(activeSurviving);
  const allRemoteSet = new Set(allRemotePaths);

  // Family-aware NemoChonk check: a NemoChonk `config.json` (or `params.json`)
  // requires `tekken.json` in the surviving set even when `config.json` exists.
  let needsTekken = !activeSurvivingSet.has('config.json') && activeSurvivingSet.has('params.json');
  if (activeSurvivingSet.has('config.json')) {
    const hfConfig = remoteConfig !== undefined ? remoteConfig : readJsonConfigObjectSync(outputDir, 'config.json');
    needsTekken =
      isNemoChonkConfig(hfConfig) ||
      (activeSurvivingSet.has('params.json') && isNemoChonkConfig(readJsonConfigObjectSync(outputDir, 'params.json')));
    if (needsTekken && !activeSurvivingSet.has('tekken.json')) {
      return 'tekken.json';
    }
  }

  const indexTakesPrecedence = prefersSafetensorsIndexOverSingleFile(outputDir, activeSurvivingSet, remoteConfig);
  const singleWeightCandidates = {
    hasModel: activeSurvivingSet.has('model.safetensors'),
    hasWeights: activeSurvivingSet.has('weights.safetensors'),
    hasConsolidated: activeSurvivingSet.has('consolidated.safetensors'),
  };
  const hasSingleHf = singleWeightCandidates.hasModel || singleWeightCandidates.hasWeights;
  const hasSingleConsolidated = singleWeightCandidates.hasConsolidated;
  const hasAnySafetensors = activeSurviving.some((file) => file.endsWith('.safetensors'));
  const hasNonSafetensorsWeight = activeSurviving.some(
    (file) => file.endsWith('.pdiparams') || (file.endsWith('.gguf') && !isGgufCompanionName(basename(file))),
  );

  let hasActiveSafetensorsIndex = false;
  for (const indexFileName of SAFETENSORS_INDEX_FILES) {
    const inSurviving = activeSurvivingSet.has(indexFileName);
    const remoteHasIndex = allRemoteSet.has(indexFileName);
    const filteredOutIndex =
      !inSurviving &&
      remoteHasIndex &&
      hasAnySafetensors &&
      !hasNonSafetensorsWeight &&
      (pruneSet.has(indexFileName) || (isGlobRun && isComplete));

    if (!inSurviving && !filteredOutIndex) continue;

    // Standard HF families whose loaders read single-file weights before
    // `model.safetensors.index.json` skip validating a coexisting index.
    if (indexFileName === 'model.safetensors.index.json' && !indexTakesPrecedence && hasSingleHf && inSurviving) {
      continue;
    }

    const remoteShards = remoteHasIndex
      ? await fetchRemoteIndexShards(opts.modelName, indexFileName, opts.accessToken, opts.revision)
      : null;
    const localShards = remoteShards === null ? readSafetensorsIndexShards(outputDir, indexFileName) : null;
    const knownShards = remoteShards ?? localShards;

    const singleFileOverrides =
      !inSurviving &&
      (!remoteHasIndex || knownShards !== null) &&
      hasStandaloneSingleWeight(indexFileName, singleWeightCandidates, knownShards);
    if (singleFileOverrides) continue;

    if (inSurviving) hasActiveSafetensorsIndex = true;

    if (remoteShards !== null) {
      const missing = remoteShards.filter((shard) => !activeSurvivingSet.has(shard));
      if (missing.length > 0) {
        return `required shard(s) referenced by ${indexFileName}: ${missing.join(', ')}`;
      }
      if (!inSurviving) {
        return `required shard index ${indexFileName}`;
      }
      if (needsTekken) break;
      continue;
    }

    if (localShards !== null) {
      // Only flag shards still present in the remote repo so a legitimate
      // upstream layout switch (where old shards disappeared remotely) is not
      // blocked when the remote index could not be fetched during preflight.
      const missing = localShards.filter((shard) => !activeSurvivingSet.has(shard) && allRemoteSet.has(shard));
      if (missing.length > 0) {
        return `required shard(s) referenced by ${indexFileName}: ${missing.join(', ')}`;
      }
      if (needsTekken && inSurviving && localShards.every((shard) => activeSurvivingSet.has(shard))) {
        break;
      }
    }

    if (filteredOutIndex) {
      return `required shard index ${indexFileName}`;
    }
  }

  // Unindexed numbered safetensors split shard sets (e.g.
  // `consolidated-00001-of-00002.safetensors`, `model-00001-of-00002.safetensors`):
  // match `model-discovery.ts` by requiring every shard `1..=total` in every
  // surviving group, and refusing to prune/omit an entire primary shard group
  // unless a complete replacement primary layout survives.
  if (!hasActiveSafetensorsIndex && !hasSingleHf && !hasSingleConsolidated && !hasNonSafetensorsWeight) {
    const unindexedReason = findMissingUnindexedPrimaryReason({
      activeSurviving,
      manifestCandidates: [...pruneList, ...allRemotePaths],
      isShardAvailable: (shard) => activeSurvivingSet.has(shard),
      needsTekken,
    });
    if (unindexedReason !== null) {
      return unindexedReason;
    }
  }

  return null;
}

/**
 * Post-download, pre-prune check against files on disk: validates NemoChonk
 * `tekken.json` and every shard referenced by surviving safetensors index files
 * (or unindexed numbered shard groups) BEFORE deleting `pruneList` or
 * publishing `.mlx-download-complete.json`.
 */
function findIncompleteOnDiskReason(opts: {
  outputDir: string;
  surviving: readonly string[];
  pruneList: readonly string[];
  allRemotePaths: readonly string[];
  enforceCertifiedShardMembership: boolean;
}): string | null {
  const { outputDir, surviving, pruneList, allRemotePaths, enforceCertifiedShardMembership } = opts;
  const pruneSet = new Set(pruneList);
  const activeSurviving = surviving.filter((file) => !pruneSet.has(file));
  const activeSurvivingSet = new Set(activeSurviving);
  const allRemoteSet = new Set(allRemotePaths);

  const needsTekken = requiresTekkenTokenizer(outputDir, activeSurvivingSet);
  if (needsTekken) {
    if (!activeSurvivingSet.has('tekken.json') || !isValidTekkenJson(outputDir)) {
      return 'tekken.json';
    }
  }

  const indexTakesPrecedence = prefersSafetensorsIndexOverSingleFile(outputDir, activeSurvivingSet);
  const singleWeightCandidates = {
    hasModel:
      activeSurvivingSet.has('model.safetensors') && isNonEmptyRegularFile(join(outputDir, 'model.safetensors')),
    hasWeights:
      activeSurvivingSet.has('weights.safetensors') && isNonEmptyRegularFile(join(outputDir, 'weights.safetensors')),
    hasConsolidated:
      activeSurvivingSet.has('consolidated.safetensors') &&
      isNonEmptyRegularFile(join(outputDir, 'consolidated.safetensors')),
  };
  const hasSingleHf = singleWeightCandidates.hasModel || singleWeightCandidates.hasWeights;
  const hasSingleConsolidated = singleWeightCandidates.hasConsolidated;
  const hasAnySafetensors = activeSurviving.some((file) => file.endsWith('.safetensors'));
  const hasNonSafetensorsWeight = activeSurviving.some(
    (file) => file.endsWith('.pdiparams') || (file.endsWith('.gguf') && !isGgufCompanionName(basename(file))),
  );

  let hasActiveSafetensorsIndex = false;
  for (const indexFileName of SAFETENSORS_INDEX_FILES) {
    const indexOnDisk = isPathOccupiedSync(join(outputDir, indexFileName));
    const indexPruned = pruneSet.has(indexFileName);
    if (indexFileName === 'model.safetensors.index.json' && !indexTakesPrecedence && hasSingleHf && !indexPruned) {
      continue;
    }
    const shardsOnDisk = indexOnDisk ? readSafetensorsIndexShards(outputDir, indexFileName) : null;
    const singleFileOverrides =
      indexPruned &&
      (!allRemoteSet.has(indexFileName) || shardsOnDisk !== null) &&
      hasStandaloneSingleWeight(indexFileName, singleWeightCandidates, shardsOnDisk);
    if (singleFileOverrides) continue;

    if (indexOnDisk && !indexPruned) {
      hasActiveSafetensorsIndex = true;
      if (shardsOnDisk === null) {
        return `valid shard index ${indexFileName}`;
      }
      const missing = shardsOnDisk.filter(
        (shard) =>
          pruneSet.has(shard) ||
          (enforceCertifiedShardMembership && !activeSurvivingSet.has(shard)) ||
          !isNonEmptyRegularFile(join(outputDir, shard)),
      );
      if (missing.length > 0) {
        return `required shard(s) referenced by ${indexFileName}: ${missing.join(', ')}`;
      }
      if (needsTekken) break;
    } else if (indexPruned && allRemoteSet.has(indexFileName) && hasAnySafetensors && !hasNonSafetensorsWeight) {
      return `required shard index ${indexFileName}`;
    }
  }

  if (!hasActiveSafetensorsIndex && !hasSingleHf && !hasSingleConsolidated && !hasNonSafetensorsWeight) {
    const unindexedReason = findMissingUnindexedPrimaryReason({
      activeSurviving,
      manifestCandidates: enforceCertifiedShardMembership ? [...pruneList, ...allRemotePaths] : pruneList,
      isShardAvailable: (shard) =>
        !pruneSet.has(shard) &&
        (!enforceCertifiedShardMembership || activeSurvivingSet.has(shard)) &&
        isNonEmptyRegularFile(join(outputDir, shard)),
      needsTekken,
    });
    if (unindexedReason !== null) {
      return unindexedReason;
    }
  }

  return null;
}

async function verifyDownload(
  outputDir: string,
  weightFiles: string[],
  requiredFiles: readonly ListFileEntry[] = [],
  opts?: {
    pruneSet?: ReadonlySet<string>;
    certifiedSet?: ReadonlySet<string>;
  },
): Promise<boolean> {
  console.log('\nVerifying download...');

  let allPresent = true;
  const pruneSet = opts?.pruneSet ?? new Set<string>();
  const certifiedSet = opts?.certifiedSet;

  const hasHfConfig = existsSync(join(outputDir, 'config.json')) && !pruneSet.has('config.json');
  const hasParams = existsSync(join(outputDir, 'params.json')) && !pruneSet.has('params.json');
  const hasTekkenFile = existsSync(join(outputDir, 'tekken.json')) && !pruneSet.has('tekken.json');
  const tekkenValid =
    hasTekkenFile && (certifiedSet === undefined || certifiedSet.has('tekken.json')) && isValidTekkenJson(outputDir);

  let indexTakesPrecedence = false;
  let needsTekken = false;
  if (hasHfConfig) {
    console.log('  ✓ config.json');
    const hfConfig = readJsonConfigObjectSync(outputDir, 'config.json');
    const paramsConfig = hasParams ? readJsonConfigObjectSync(outputDir, 'params.json') : undefined;
    indexTakesPrecedence =
      (hfConfig !== undefined && hasIndexPrecedenceConfig(hfConfig)) ||
      (paramsConfig !== undefined && hasIndexPrecedenceConfig(paramsConfig));
    needsTekken =
      (hfConfig !== undefined && isNemoChonkConfig(hfConfig)) ||
      (paramsConfig !== undefined && isNemoChonkConfig(paramsConfig));
    if (needsTekken) {
      if (tekkenValid) {
        console.log('  ✓ tekken.json');
      } else {
        console.error('  ✗ Missing or invalid required file: tekken.json');
        allPresent = false;
      }
    }
  } else if (hasParams) {
    indexTakesPrecedence = true;
    needsTekken = true;
    const paramsConfig = readJsonConfigObjectSync(outputDir, 'params.json');
    if (paramsConfig === undefined) {
      console.error('  ✗ Invalid required file: params.json');
      allPresent = false;
    } else {
      console.log('  ✓ params.json');
    }
    if (tekkenValid) {
      console.log('  ✓ tekken.json');
    } else {
      console.error('  ✗ Missing or invalid required file: tekken.json');
      allPresent = false;
    }
  } else {
    if (hasTekkenFile) {
      console.error('  ✗ Missing required file: params.json');
    } else {
      console.error('  ✗ Missing required file: config.json (or params.json + tekken.json)');
    }
    allPresent = false;
  }

  if (weightFiles.length === 0) {
    console.error('  ✗ No weight files found');
    allPresent = false;
  }

  for (const file of weightFiles) {
    const path = join(outputDir, file);
    if (!isNonEmptyRegularFile(path)) {
      console.error(`  ✗ Missing or empty weight file: ${file}`);
      allPresent = false;
    } else {
      console.log(`  ✓ ${file}`);
    }
  }

  for (const file of requiredFiles) {
    const path = join(outputDir, file.path);
    let ok = false;
    try {
      const stat = statSync(path);
      ok = stat.isFile() && (file.size <= 0 || stat.size === file.size);
    } catch {
      ok = false;
    }
    if (!ok) {
      console.error(`  ✗ Missing or incomplete required file: ${file.path}`);
      allPresent = false;
    } else {
      console.log(`  ✓ ${file.path}`);
    }
  }

  // Verify every shard referenced by any surviving safetensors shard index.
  const hasSingleHfWeight =
    (isNonEmptyRegularFile(join(outputDir, 'model.safetensors')) && !pruneSet.has('model.safetensors')) ||
    (isNonEmptyRegularFile(join(outputDir, 'weights.safetensors')) && !pruneSet.has('weights.safetensors'));
  const hasSingleConsolidatedWeight =
    isNonEmptyRegularFile(join(outputDir, 'consolidated.safetensors')) && !pruneSet.has('consolidated.safetensors');
  let hasActiveIndex = false;
  for (const indexFileName of SAFETENSORS_INDEX_FILES) {
    if (indexFileName === 'model.safetensors.index.json' && !indexTakesPrecedence && hasSingleHfWeight) continue;
    if (!isPathOccupiedSync(join(outputDir, indexFileName)) || pruneSet.has(indexFileName)) continue;
    hasActiveIndex = true;
    const shards = readSafetensorsIndexShards(outputDir, indexFileName);
    if (shards === null) {
      console.error(`  ✗ Invalid or empty shard index: ${indexFileName}`);
      allPresent = false;
      if (needsTekken) break;
      continue;
    }
    for (const shard of shards) {
      const excluded = pruneSet.has(shard) || (certifiedSet !== undefined && !certifiedSet.has(shard));
      if (excluded || !isNonEmptyRegularFile(join(outputDir, shard))) {
        console.error(`  ✗ Missing or incomplete indexed shard (${indexFileName}): ${shard}`);
        allPresent = false;
      }
    }
    if (needsTekken) break;
  }

  if (!hasActiveIndex && !hasSingleHfWeight && !hasSingleConsolidatedWeight) {
    const missingUnindexedShards = findMissingUnindexedSplitShards(
      weightFiles,
      (shard) =>
        !pruneSet.has(shard) &&
        (certifiedSet === undefined || certifiedSet.has(shard)) &&
        isNonEmptyRegularFile(join(outputDir, shard)),
    );
    for (const shard of missingUnindexedShards) {
      console.error(`  ✗ Missing or incomplete unindexed shard: ${shard}`);
      allPresent = false;
    }
  }

  return allPresent;
}

/** The assets-repo sidecar selection, resolved before anything is written. */
interface AssetSidecarPlan {
  /** Root-level candidates the primary selection does not already ship. */
  candidates: ListFileEntry[];
  /** The commit the candidates were listed at; `null` only when unresolvable AND optional (repair runs). */
  revision: string | null;
}

/**
 * Work out which tokenizer/config sidecars `--assets-repo` would supply —
 * WITHOUT touching `outputDir`. The result feeds the preflight guards: the
 * prune/certify computation needs the sidecar set before the download loop
 * runs, because both the loop and {@link fetchAssetSidecars} write IN PLACE
 * and any refusal that claims "the installed directory is unchanged" must
 * precede the first byte written.
 *
 * The primary repo's own manifest (`primaryPaths`) is authoritative for
 * everything it ships: a path it lists is never fetched from the assets repo,
 * regardless of content differences — the same precedence the dashboard
 * downloader applies. Without that rule a `--force` run would overwrite a
 * GGUF repo's customized config or template with the base model's copy.
 */
async function planAssetSidecars(opts: {
  assetsRepo: string;
  accessToken: string | undefined;
  primaryPaths: ReadonlySet<string>;
  /** Fail instead of installing against mutable `main` when the revision cannot be pinned. */
  requireRevision: boolean;
}): Promise<AssetSidecarPlan> {
  const resolved = await resolveRemoteRevision(opts.assetsRepo, opts.accessToken);
  if (resolved === null && opts.requireRevision) {
    // Installing against mutable `main` would publish sidecars with no
    // provenance at all: the dashboard would report the model installed and
    // could never surface a later tokenizer or template fix. A clear,
    // retryable failure beats a permanently untracked install.
    throw new Error(
      `Could not resolve the latest revision of "${opts.assetsRepo}"; refusing to install sidecar files that could never receive updates. ` +
        `Re-run when the network is reachable.`,
    );
  }
  const revision = resolved ?? undefined;
  const { allFiles } = await getModelFiles(opts.assetsRepo, opts.accessToken, undefined, revision);
  const candidates = pickAssetSidecars(allFiles).filter((file) => !opts.primaryPaths.has(file.path));
  if (candidates.length === 0) {
    console.warn(`  No tokenizer/config sidecars found in ${opts.assetsRepo}\n`);
  }
  return { candidates, revision: revision ?? null };
}

/**
 * Top up the tokenizer/config sidecars a GGUF repo lacks, applying a
 * {@link planAssetSidecars} plan.
 *
 * Runs after the primary download, is idempotent (a sidecar already on disk
 * with the manifest size — content hash when the run is in verify mode — is
 * skipped), and never overwrites a file the PRIMARY repo itself shipped (the
 * plan already excluded those): `config.json` from a GGUF repo describes its
 * own quantization and wins over the base repo's. Files the primary repo did
 * not ship (tokenizer.json, tokenizer_config.json, chat_template.jinja, …)
 * are written from the assets repo at the plan's resolved revision.
 *
 * `ensured` is ALWAYS the full plan — every candidate is either verified on
 * disk or (re)written — which is what lets the preflight treat the planned
 * names as the installed sidecar set. A fetch that throws never reaches the
 * marker write, same as a failed primary download.
 *
 * Deliberately NOT recorded in the completion marker: marker entries are
 * judged for pruning against the primary repo's remote tree only
 * (`computePruneList`), so listing sidecars there would delete them on a
 * later full sync. The top-up re-verifies them on every downloading run
 * instead. (The dashboard records them because its prune judges the staging
 * manifest, where an unlisted sidecar would be quarantined instead.)
 */
async function fetchAssetSidecars(opts: {
  assetsRepo: string;
  outputDir: string;
  cacheDir: string;
  accessToken: string | undefined;
  plan: AssetSidecarPlan;
}): Promise<{ ensured: string[]; repo: string; revision: string | null }> {
  const { candidates } = opts.plan;
  const revision = opts.plan.revision ?? undefined;
  if (candidates.length === 0) {
    return { ensured: [], repo: opts.assetsRepo, revision: opts.plan.revision };
  }

  console.log(`Fetching ${candidates.length} tokenizer/config sidecar(s) from ${opts.assetsRepo}...\n`);
  // Every candidate that ends up on disk — downloaded or already current — is
  // part of this install and must reach the completion marker.
  const fetched: string[] = [];
  for (const file of candidates) {
    const destPath = join(opts.outputDir, file.path);
    // ALWAYS content-verify a present sidecar, independent of the primary
    // repo's marker: the assets repo evolves on its own revision, so a
    // tokenizer/template fix that keeps the same byte length is invisible to
    // a size check and would otherwise stay stale forever.
    if (existsSync(destPath) && (await fileUpToDate(destPath, file))) {
      console.log(`  ${file.path} — already present and verified, skipping`);
      fetched.push(file.path);
      continue;
    }
    console.log(`  ${file.path} (${formatBytes(file.size)})...`);
    const snapshotPath = await withRetries(`sidecar ${file.path}`, () =>
      downloadFileToCacheDir({
        repo: { type: 'model', name: opts.assetsRepo },
        path: file.path,
        cacheDir: opts.cacheDir,
        accessToken: opts.accessToken,
        revision,
      }),
    );
    await replaceWithCopy(snapshotPath, destPath);
    fetched.push(file.path);
  }
  console.log('');
  return { ensured: fetched, repo: opts.assetsRepo, revision: opts.plan.revision };
}

/**
 * Put a new copy of `from` at `to`. The name at `to` is removed first and the copy is exclusive, so a write never goes
 * through it: in a folder the dashboard's Locate made, that name is a second name of, or a link to, a user's file.
 */
async function replaceWithCopy(from: string, to: string): Promise<void> {
  await rm(to, { force: true });
  await copyFile(from, to, constants.COPYFILE_EXCL);
}

export async function run(argv: string[]) {
  const { values: args } = parseArgs({
    args: argv,
    options: {
      model: {
        type: 'string',
        short: 'm',
        default: DEFAULT_MODEL,
      },
      output: {
        type: 'string',
        short: 'o',
      },
      glob: {
        type: 'string',
        short: 'g',
        multiple: true,
      },
      'assets-repo': {
        type: 'string',
      },
      complete: {
        type: 'boolean',
      },
      force: {
        type: 'boolean',
        default: false,
      },
      help: {
        type: 'boolean',
        short: 'h',
        default: false,
      },
      'set-token': {
        type: 'boolean',
        default: false,
      },
      'cache-dir': {
        type: 'string',
      },
    },
  });

  if (args.help) {
    printHelp();
    return;
  }

  if (args['set-token']) {
    await setToken();
    return;
  }

  const modelName = args.model!;
  const globPatterns = args.glob;
  const assetsRepo = args['assets-repo'];
  const modelSlug = modelName.split('/').pop()!.toLowerCase();
  const outputDir = resolve(args.output ?? join(resolveModelsDir(), modelSlug));

  const HUGGINGFACE_TOKEN = await resolveHuggingFaceToken();

  if (!HUGGINGFACE_TOKEN) {
    console.warn('No HuggingFace token found, the model will download with anonymous access');
  }

  const title = `${modelName} Model Download from HuggingFace`;
  const boxWidth = Math.max(title.length + 6, 58);
  const padding = Math.floor((boxWidth - title.length - 2) / 2);
  const rightPadding = boxWidth - title.length - padding;
  console.log('╔' + '═'.repeat(boxWidth) + '╗');
  console.log('║' + ' '.repeat(padding) + title + ' '.repeat(rightPadding) + '║');
  console.log('╚' + '═'.repeat(boxWidth) + '╝\n');

  console.log(`Model: ${modelName}`);
  if (globPatterns?.length) {
    console.log(`Filter: ${globPatterns.join(', ')}`);
  }
  if (assetsRepo !== undefined) {
    console.log(`Assets: ${assetsRepo}`);
  }
  console.log(`Output: ${outputDir}\n`);

  const force = args.force ?? false;
  const remoteSha = await resolveRemoteRevision(modelName, HUGGINGFACE_TOKEN);
  if (remoteSha === null) {
    console.warn('Could not resolve the latest revision from HuggingFace; update check disabled for this run.\n');
  }

  let cachedManifest: Awaited<ReturnType<typeof getModelFiles>> | null = null;
  let completion: DownloadCompletion | null = null;
  let existingTopLevelFiles: string[] = [];
  // Content-hash verification is needed exactly when local files might be
  // STALE: the dir predates this run and either no current marker proves it
  // matches `remoteSha`, or the user forced a re-verify. A fresh dir or a
  // current-marker dir only ever needs the cheap size check.
  let verifyContent = false;
  /** Resolved sidecar source, recorded in the completion marker when present. */
  let sidecarSource: { repo: string; revision: string } | null = null;
  /** Sidecar paths installed from that source, listed in the completion marker. */
  let sidecarPaths: string[] = [];
  const cacheDir = args['cache-dir'] ? resolve(args['cache-dir']) : DEFAULT_CACHE_DIR;

  /**
   * Run the requested assetsRepo sidecar pass before an early success return.
   *
   * The completion short-circuits below return without ever reaching the
   * download loop, so without this a run whose only remaining work is the
   * tokenizer sidecars — a retry after a sidecar fetch failed, or a
   * directory installed before `--assets-repo` existed — would print success
   * and keep the broken tool-calling state the flag exists to fix.
   * Idempotent: present files are skipped by size (by hash under `--force`).
   */
  const repairSidecarsBeforeReturn = async (): Promise<void> => {
    if (assetsRepo === undefined) return;
    cachedManifest ??= await getModelFiles(modelName, HUGGINGFACE_TOKEN, globPatterns);
    // Only the paths this run's selection ACTUALLY stages count as primary
    // supplied: a file the repo lists but the globs/CORE_FILES do not select
    // is not on disk, so excluding it would lose the sidecar entirely.
    const primaryNames = new Set(cachedManifest.filesToDownload.map((file) => file.path));
    // Repairing an EXISTING install: a transient resolution failure must not
    // fail the run — the marker keeps the provenance it already recorded.
    const plan = await planAssetSidecars({
      assetsRepo,
      accessToken: HUGGINGFACE_TOKEN,
      primaryPaths: primaryNames,
      requireRevision: false,
    });
    // But best-effort still requires an immutable revision. Without one,
    // `fetchAssetSidecars` would download from MUTABLE `main`, overwrite live
    // install files, and the marker write below would keep the OLD pinned
    // `assetsRevision` — provenance that lies about where the bytes came
    // from, and a branch move mid-run would mix revisions. The repair is
    // skipped instead; the install keeps the sidecars it already has and a
    // later run with a resolvable revision repairs it then. This also covers
    // the `planned.length === 0 && revision === null` case: nothing to do.
    if (plan.revision === null) {
      console.warn(`Could not resolve the latest revision of "${assetsRepo}"; skipping sidecar repair for this run.\n`);
      return;
    }
    const planned = plan.candidates.map((file) => file.path);
    // The refusal below claims the install is unchanged, so it must run on
    // the plan BEFORE any sidecar is fetched — `ensured` is always the full
    // plan, making the planned names exactly the set the fetch would leave
    // on disk (a failed fetch throws before the marker write anyway).
    let stale: string[] = [];
    let surviving: string[] = [];
    if (completion !== null && (planned.length > 0 || plan.revision !== null)) {
      const plannedSet = new Set(planned);
      // Obsolete candidates go too: initializing from every old entry would
      // keep a file the assets repo REMOVED on disk and listed while the new
      // revision is recorded — discovery reports current and the runtime keeps
      // consuming it.
      stale = completion.files.filter(
        (file) => ASSET_SIDECAR_CANDIDATES.includes(file) && !primaryNames.has(file) && !plannedSet.has(file),
      );
      const listed = new Set(completion.files);
      // Planned candidates count as present without an existsSync gate: the
      // fetch below ensures every one of them, or the run throws first.
      for (const path of planned) listed.add(path);
      for (const file of stale) listed.delete(file);
      surviving = [...listed].sort();
      const missingTekken =
        requiresTekkenTokenizer(outputDir, new Set(surviving)) && !surviving.includes('tekken.json');
      if (stale.length > 0 && (!hasModelConfig(surviving) || !surviving.some(isLoadableWeightFile) || missingTekken)) {
        throw new Error(
          `Refusing to apply "${assetsRepo}" sidecar removals: they would leave no loadable checkpoint. ` +
            `The installed directory is unchanged.`,
        );
      }
    }
    const topUp = await fetchAssetSidecars({
      assetsRepo,
      outputDir,
      cacheDir,
      accessToken: HUGGINGFACE_TOKEN,
      plan,
    });
    sidecarSource = topUp.revision !== null ? { repo: topUp.repo, revision: topUp.revision } : null;
    sidecarPaths = topUp.ensured;
    // The repair just wrote (or verified) files inside an install whose marker
    // the caller is about to accept as current: without re-finalizing, those
    // files stay UNLISTED — a deletion would not invalidate the marker — and an
    // advanced assets revision stays unpinned, which is the update badge that
    // can never clear. Only ever touches an existing marker (this is a repair,
    // not a first install). `ensured` === the plan, so this gate is the same
    // predicate the preflight above computed `stale`/`surviving` under.
    if (completion !== null && (sidecarPaths.length > 0 || sidecarSource !== null)) {
      // Delete BEFORE publishing the updated marker, same rule as the
      // dashboard: a failure must leave the marker able to derive the same set
      // again.
      for (const file of stale) await rm(join(outputDir, file), { force: true });
      await writeCompletion(outputDir, {
        ...completion,
        files: surviving,
        ...(sidecarSource !== null ? { assetsRepo: sidecarSource.repo, assetsRevision: sidecarSource.revision } : {}),
      });
    }
  };

  if (existsSync(outputDir)) {
    existingTopLevelFiles = await readdir(outputDir);
    const hasGguf = existingTopLevelFiles.some((f) => f.endsWith('.gguf'));
    completion = await readCompletion(outputDir);
    assertCompletionRepoCompatible(completion, modelName, outputDir);
    const markerCurrent = remoteSha !== null && isCompletionCurrent(completion, modelName, remoteSha);
    if (remoteSha === null) {
      // Legacy local-only behavior, byte-for-byte: without a resolvable
      // upstream revision there is nothing to compare against.
      if (isModelAlreadyDownloaded(outputDir, existingTopLevelFiles)) {
        await repairSidecarsBeforeReturn();
        console.log('Model already downloaded!\n');
        console.log('To re-download, delete the output directory first:');
        console.log(`   rm -rf ${outputDir}\n`);
        return;
      }
      if (hasGguf && !globPatterns?.length) {
        // Manifest-aware completeness: a multi-variant GGUF repo where a
        // prior interrupted run left only one variant on disk must not exit
        // as "already downloaded" — only short-circuit when EVERY remote
        // `.gguf` is present locally. The extra listing round-trip on the
        // hot path is intentional; correctness wins over the ~200ms saved.
        console.log('Fetching file list from HuggingFace...\n');
        cachedManifest = await getModelFiles(modelName, HUGGINGFACE_TOKEN, globPatterns);
        const remoteBasenames = cachedManifest.allFiles.map((f) => f.path.split('/').pop() ?? f.path);
        if (isGgufRepoComplete(existingTopLevelFiles, remoteBasenames)) {
          await repairSidecarsBeforeReturn();
          console.log('GGUF file(s) already downloaded!\n');
          console.log('To re-download, delete the output directory first:');
          console.log(`   rm -rf ${outputDir}\n`);
          return;
        }
        const missing = cachedManifest.allFiles.filter(
          (f) => f.path.endsWith('.gguf') && !existingTopLevelFiles.includes(f.path.split('/').pop() ?? f.path),
        );
        if (missing.length > 0) {
          console.log(`Detected ${missing.length} missing GGUF file(s); resuming download...`);
          for (const f of missing) {
            console.log(`  ${f.path}${f.size ? ` (${formatBytes(f.size)})` : ''}`);
          }
          console.log('');
        }
      }
      // Glob runs are manifest-aware for the same reason: "at least one
      // local hit" (`isGlobVariantPresent`) does not prove the whole
      // glob-matched set is present, so completeness is checked against
      // the remote manifest before declaring "already downloaded".
      if (hasGguf && globPatterns?.length && isGlobVariantPresent(existingTopLevelFiles, globPatterns)) {
        if (cachedManifest === null) {
          console.log('Fetching file list from HuggingFace...\n');
          cachedManifest = await getModelFiles(modelName, HUGGINGFACE_TOKEN, globPatterns);
        }
        const remoteBasenames = cachedManifest.allFiles.map((f) => f.path.split('/').pop() ?? f.path);
        if (
          isGlobMatchedSetComplete(existingTopLevelFiles, remoteBasenames, globPatterns) &&
          !(await globSetLacksProjector(
            outputDir,
            existingTopLevelFiles,
            cachedManifest.allFiles.map((f) => f.path),
            globPatterns,
          )) &&
          !(await globSetLacksDraft(
            outputDir,
            existingTopLevelFiles,
            cachedManifest.allFiles.map((f) => f.path),
            globPatterns,
            parseMuseTargetGeometryFromConfig(cachedManifest.remoteConfig),
          ))
        ) {
          await repairSidecarsBeforeReturn();
          console.log('Matched files already downloaded!\n');
          console.log('To re-download, delete the output directory first:');
          console.log(`   rm -rf ${outputDir}\n`);
          return;
        }
        const missing = cachedManifest.filesToDownload.filter((f) => {
          const basename = f.path.split('/').pop() ?? f.path;
          return !existingTopLevelFiles.includes(basename);
        });
        if (missing.length > 0) {
          console.log(`Detected ${missing.length} missing file(s); resuming download...`);
          for (const f of missing) {
            console.log(`  ${f.path}${f.size ? ` (${formatBytes(f.size)})` : ''}`);
          }
          console.log('');
        }
      }
    } else if (markerCurrent && !force) {
      // Same revision as the last successful sync. For a whole-model run with
      // every marker file still on disk AND a locally complete model shape
      // there is nothing to do. The shape predicate is load-bearing: a
      // selection-only marker from a `--glob` run must not satisfy a full
      // run's short-circuit. A glob run (selection may not be satisfied by
      // the marker), missing files, or an incomplete shape fall through — at
      // an unchanged revision the size-only per-file skip is trustworthy, so
      // the loop stays cheap.
      if (
        !globPatterns?.length &&
        canShortCircuitFullRun(completion!, outputDir, isModelAlreadyDownloaded(outputDir, existingTopLevelFiles))
      ) {
        const compatFiles = completion!.files.filter(isCompatTokenizerPath);
        const isValidNonEmptyFile = (relPath: string): boolean => {
          try {
            const st = statSync(join(outputDir, relPath));
            return st.isFile() && st.size > 0;
          } catch {
            return false;
          }
        };
        const needsTekken = requiresTekkenTokenizer(outputDir, new Set(existingTopLevelFiles));
        const hasCertifiedTokenizer = needsTekken
          ? completion!.files.includes('tekken.json') && isValidTekkenJson(outputDir)
          : isValidNonEmptyFile('tokenizer.json') ||
            (compatFiles.includes('tokenizer-compat/tokenizer.json') &&
              compatFiles.includes('tokenizer-compat/chat_template.jinja') &&
              compatFiles.every(isValidNonEmptyFile));
        const hasCertifiedAlignmentTokenizer = hasCertifiedLocalAlignmentTokenizer(outputDir, completion!.files);
        if (hasCertifiedTokenizer && hasCertifiedAlignmentTokenizer) {
          await repairSidecarsBeforeReturn();
          console.log(`Model already up to date (revision ${remoteSha.slice(0, 7)}).\n`);
          console.log('Use --force to re-verify every file against upstream.\n');
          return;
        }
        // No root `tokenizer.json` and no certified full `tokenizer-compat/*` set:
        // inspect the pinned remote manifest once so repos shipping `tiktoken.model`
        // (e.g. Cloudflare/clef-2), `tokenizer-compat/*` (e.g. Qwen4 NVFP4),
        // `tekken.json` (NemoChonk), or `alignment_tokenizer/*` (Cohere-ASR v2)
        // verify exact byte size and repair missing, uncertified, or truncated
        // tokenizer assets while reusing already-present shards, and tokenizer-less
        // repos (e.g. DFlash2 drafts) still short-circuit cleanly — failing open to
        // the already-validated local marker if the tree endpoint is temporarily
        // unreachable.
        let missingTokenizer = false;
        try {
          console.log('Fetching file list from HuggingFace...\n');
          cachedManifest = await getModelFiles(
            modelName,
            HUGGINGFACE_TOKEN,
            globPatterns,
            remoteSha,
            completion!.files,
          );
          missingTokenizer = cachedManifest.filesToDownload.some((f) => {
            const isTekkenTarget = needsTekken && f.path === 'tekken.json';
            if (
              !isTekkenTarget &&
              f.path !== 'tiktoken.model' &&
              !isCompatTokenizerPath(f.path) &&
              !isAlignmentTokenizerPath(f.path)
            ) {
              return false;
            }
            if (!completion!.files.includes(f.path)) return true;
            if (isTekkenTarget && !isValidTekkenJson(outputDir)) {
              return true;
            }
            if (isAlignmentTokenizerPath(f.path) && !isValidAlignmentTokenizerJson(outputDir, f.path)) {
              return true;
            }
            try {
              const st = statSync(join(outputDir, f.path));
              return !st.isFile() || (f.size > 0 && st.size !== f.size);
            } catch {
              return true;
            }
          });
        } catch {
          cachedManifest = null;
          missingTokenizer = false;
        }
        if (!missingTokenizer) {
          await repairSidecarsBeforeReturn();
          console.log(`Model already up to date (revision ${remoteSha.slice(0, 7)}).\n`);
          console.log('Use --force to re-verify every file against upstream.\n');
          return;
        }
      }
    } else {
      verifyContent = true;
      if (force) {
        console.log('Re-verifying every file against upstream (--force)...\n');
      } else if (completion === null) {
        console.log('No download marker found; verifying local files against upstream...\n');
      } else if (completion.scope === 'partial') {
        console.log('Partial or interrupted download marker found; verifying local files against upstream...\n');
      } else {
        console.log(
          `Upstream revision changed (${completion.revision.slice(0, 7)} → ${remoteSha.slice(0, 7)}); syncing...\n`,
        );
      }
      // Keep downloader ownership if this sync fails, while preventing the
      // old marker from satisfying CLI/dashboard completion gates during the
      // in-place update. The final marker write below replaces this atomically.
      // A foreign marker was refused above, before any mutation.
      if (completion !== null && completion.repo === modelName) {
        await writeCompletion(outputDir, markCompletionPartial(completion));
      }
    }
  }

  // Foreign markers were refused before mutation. This still narrows null to
  // genuinely marker-less/invalid legacy directories for finalization.
  const previousCompletion = sameRepoCompletion(completion, modelName);

  // The marker was downgraded to `partial` above so a mid-sync CRASH cannot
  // satisfy completion gates — but a deterministic refusal or a selection
  // with no weights is not a crash: the install it found is still valid, and
  // leaving `partial` would strand it as present-but-uncertified with no
  // update affordance. A run that certifies nothing restores the found
  // marker instead: installed at its previous revision, out of date, and
  // repairable through the normal update path. Best-effort — a failed
  // restore must not mask the error the caller is reporting (the dir then
  // keeps the partial marker, same as an interrupted run).
  const restoreCompletionMarker = async (): Promise<void> => {
    if (previousCompletion === null) return;
    try {
      await writeCompletion(outputDir, previousCompletion);
    } catch {
      // Best-effort only — see above.
    }
  };

  await ensureDir(outputDir);

  // Reuse the manifest fetched during the GGUF completeness check if we
  // already have it, otherwise fetch fresh. Either way the same shape
  // is destructured below.
  if (cachedManifest === null) {
    console.log('Fetching file list from HuggingFace...\n');
  }
  let manifest: Awaited<ReturnType<typeof getModelFiles>>;
  try {
    manifest =
      cachedManifest ??
      (await getModelFiles(
        modelName,
        HUGGINGFACE_TOKEN,
        globPatterns,
        remoteSha ?? undefined,
        previousCompletion?.files,
      ));
  } catch (error) {
    // A listing failure certifies nothing and — preflight below having moved
    // every guard input ahead of the writes — cannot have written a byte:
    // restore the found marker rather than stranding the install partial.
    await restoreCompletionMarker();
    throw error;
  }
  const { filesToDownload, allFiles, components, remoteConfig } = manifest;
  let totalSize = manifest.totalSize;

  if (filesToDownload.length === 0) {
    console.error('No files matched the given criteria.\n');
    if (globPatterns?.length) {
      const ggufFiles = allFiles.filter((f) => f.path.endsWith('.gguf'));
      if (ggufFiles.length > 0) {
        console.log('Available GGUF files in this repo:');
        for (const f of ggufFiles) {
          console.log(`  ${f.path} (${formatBytes(f.size)})`);
        }
        console.log(`\nTry: mlx download model -m ${modelName} -g "<pattern>"`);
      }
    }
    // Nothing was downloaded, so the install this run found is still valid —
    // don't leave its marker downgraded (see restoreCompletionMarker).
    await restoreCompletionMarker();
    process.exit(1);
  }

  let ggufTargets: readonly (readonly string[])[] = [];
  let ggufArchitectures: readonly string[] = [];
  let projectors: GgufProjectorPlan;
  let drafts: GgufDraftPlan;
  try {
    const checked = await checkGgufTargets({
      repo: modelName,
      revision: remoteSha ?? undefined,
      paths: filesToDownload.map((file) => file.path),
      accessToken: HUGGINGFACE_TOKEN,
    });
    ggufTargets = checked.targets;
    ggufArchitectures = checked.architectures;
    const allRepoPaths = allFiles.map((file) => file.path);
    const selectedPaths = filesToDownload.map((file) => file.path);
    projectors = planGgufProjectors(ggufTargets, ggufArchitectures, allRepoPaths, selectedPaths);
    if (projectors.conflicts.length > 0) {
      const details = projectors.conflicts.map(({ weight, tied }) => `${weight} (${tied.join(', ')})`).join('; ');
      throw new Error(
        `Refusing to download ambiguous vision projectors for ${details}. Narrow the -g glob to pick one.`,
      );
    }
    drafts = planGgufDrafts(ggufTargets, ggufArchitectures, allRepoPaths, selectedPaths);
    if (drafts.conflicts.length > 0) {
      const details = drafts.conflicts.map(({ weight, tied }) => `${weight} (${tied.join(', ')})`).join('; ');
      throw new Error(`Refusing to download ambiguous DFlash drafts for ${details}. Narrow the -g glob to pick one.`);
    }
  } catch (error) {
    await restoreCompletionMarker();
    throw error;
  }
  const projectorOf = new Map<string, string>();
  for (const { path, weight } of projectors.add) {
    const file = allFiles.find((entry) => entry.path === path);
    if (file === undefined) continue;
    filesToDownload.push(file);
    totalSize += file.size ?? 0;
    projectorOf.set(path, weight);
  }
  const draftOf = new Map<string, string>();
  for (const { path, weight } of drafts.add) {
    const file = allFiles.find((entry) => entry.path === path);
    if (file === undefined) continue;
    if (!filesToDownload.some((entry) => entry.path === path)) {
      filesToDownload.push(file);
      totalSize += file.size ?? 0;
    }
    draftOf.set(path, weight);
  }
  for (const { weight, tied, unranked } of projectors.without) {
    console.log(
      tied.length > 0
        ? `No single vision projector to take beside ${weight} (${tied.join(', ')}). Name one with -g.`
        : unranked.length > 0
          ? `No vision projector beside ${weight} names a precision its loader takes (${unranked.join(', ')}): it loads text-only.`
          : `No vision projector beside ${weight} in ${modelName}: it loads text-only.`,
    );
  }
  if (projectors.without.length > 0) console.log('');
  const tiedDrafts = drafts.without.filter(({ tied }) => tied.length > 0);
  for (const { weight, tied } of tiedDrafts) {
    console.log(`No single DFlash draft to take beside ${weight} (${tied.join(', ')}). Name one with -g.`);
  }
  if (tiedDrafts.length > 0) console.log('');

  // ── Preflight: resolve every prune/certify guard input BEFORE the first
  // write. The download loop and the sidecar fetch write IN PLACE into
  // outputDir, so a refusal that claims "the installed directory is
  // unchanged" must fire here — afterwards it would be a lie, and the
  // restored marker would label a mixed-revision directory with the old
  // snapshot's name. Every input is manifest-derived (the only disk reads
  // are the pre-run `existingTopLevelFiles` listing and previous-marker
  // entries, which the loop can only rewrite via paths already inside the
  // selection), so `pruneList`/`certified` are identical to what finalizeSync
  // used to compute post-download.
  let sidecarPlan: AssetSidecarPlan | null = null;
  if (assetsRepo !== undefined) {
    try {
      sidecarPlan = await planAssetSidecars({
        assetsRepo,
        accessToken: HUGGINGFACE_TOKEN,
        primaryPaths: new Set(filesToDownload.map((file) => file.path)),
        requireRevision: true,
      });
    } catch (error) {
      // Same rule as the manifest fetch above: nothing has been written, so a
      // resolution/listing failure must not strand the found marker partial.
      await restoreCompletionMarker();
      throw error;
    }
  }
  // `ensured` is always the full plan (see fetchAssetSidecars), so the planned
  // names ARE the post-fetch sidecar set on every path that reaches
  // finalization — the post-download `existsSync` filter this replaces was
  // already a no-op there.
  const plannedSidecars = sidecarPlan?.candidates.map((file) => file.path) ?? [];

  const isGlobRun = Boolean(globPatterns?.length);
  // A --complete run's selection IS the prescribed model, so it carries
  // FULL-run semantics: the new revision is claimed (a glob run deliberately
  // under-claims, which for a catalog install left the dashboard offering an
  // update the CLI had already applied, forever) and the directory is pruned
  // to the prescription like the dashboard's own publish swap.
  const fullSemantics = !isGlobRun || args.complete === true;
  // Legacy runs (no resolvable revision) never prune or certify — finalizeSync
  // returns early on them — so their guard inputs stay empty and no refusal
  // below can fire.
  let pruneList: string[] = [];
  let certified: string[] = [];
  if (remoteSha !== null) {
    // Files the old marker recorded that the remote repo no longer has are
    // stale garbage (e.g. shards of a superseded sharding layout) — a loader
    // globbing the dir would read them. Only ever deletes old-marker entries
    // of THIS repo's marker.
    const remotePaths = allFiles.map((f) => f.path);
    // Files the marker attributes to the assetsRepo are exempt: the primary
    // tree cannot prove anything about them (they were never in it), so
    // pruning them here would delete the tool-calling sidecars this very run
    // just verified — and an install that HAS such provenance must keep its
    // candidate names exempt even when this run passed no --assets-repo.
    const exemptFromPrune = new Set<string>(plannedSidecars);
    if (assetsRepo === undefined && previousCompletion?.assetsRepo !== undefined) {
      // No assets manifest was consulted this run, so the sidecars' state is
      // unknown: every candidate name stays exempt (and recorded). When the
      // manifest WAS consulted, only the names it still supplies are exempt —
      // a candidate it dropped is pruned and dropped from the marker, instead
      // of lingering while the revision advances past it.
      for (const name of ASSET_SIDECAR_CANDIDATES) exemptFromPrune.add(name);
    }
    // A --complete run prunes and carries against the PRESCRIPTION, not the
    // whole remote tree: `allFiles` would let an unselected variant (another
    // quant the user once downloaded here) survive as "proven on remote" while
    // the marker claims the new revision — an unverified file riding along that
    // discovery can then expose as a loadable model.
    const scopedPaths =
      args.complete === true ? [...filesToDownload.map((f) => f.path), ...plannedSidecars] : remotePaths;
    pruneList =
      previousCompletion !== null
        ? computePruneList(previousCompletion.files, scopedPaths, outputDir, !fullSemantics, exemptFromPrune)
        : computeLegacyWeightPruneList(existingTopLevelFiles, scopedPaths, outputDir, !fullSemantics);
    // Legacy child checkpoints need the same layout cleanup as the root. A
    // stale single-file codec otherwise shadows newly downloaded shards and
    // would remain untracked after the first completion marker is written.
    if (previousCompletion === null && fullSemantics) {
      for (const component of components) {
        const directory = join(outputDir, component);
        if (!existsSync(directory)) continue;
        const prefix = `${component}/`;
        pruneList.push(
          ...computeLegacyWeightPruneList(
            readdirSync(directory),
            scopedPaths.filter((file) => file.startsWith(prefix)).map((file) => file.slice(prefix.length)),
            directory,
            false,
          ).map((file) => `${prefix}${file}`),
        );
      }
    }
    // The exact file list this run will certify — computed BEFORE the prune so
    // the guard and the marker agree on one set.
    certified = buildMarkerFiles(
      previousCompletion,
      scopedPaths,
      [...filesToDownload.map((f) => f.path), ...plannedSidecars],
      outputDir,
      !fullSemantics,
      exemptFromPrune,
    );
    // A FRESH install or `--complete` certification that claims a loadable model
    // must certify a valid config, required family tokenizer (`tekken.json` for
    // NemoChonk), model weights, and every shard referenced by a shard index.
    // Updates that would prune required files are caught below with a message
    // naming the removals that would break the install.
    if (pruneList.length > 0) {
      // Pruning must never destroy the install: the surviving manifest has to
      // keep a config, any required family tokenizer, weights, and every shard
      // referenced by a safetensors shard index. Fail with everything unchanged,
      // which running here before the first write makes literally true.
      const remaining = certified.filter((file) => !pruneList.includes(file));
      const incompleteReason = await findIncompletePreflightReason({
        outputDir,
        modelName,
        accessToken: HUGGINGFACE_TOKEN,
        revision: remoteSha ?? undefined,
        surviving: remaining,
        pruneList,
        allRemotePaths: remotePaths,
        remoteConfig,
        isGlobRun,
        isComplete: args.complete === true,
      });
      if (incompleteReason !== null) {
        // "Unchanged" is only honest if the marker goes back too: this run
        // already downgraded it to `partial` before downloading, so refusing
        // here would strand the install as present-but-uncertified with no
        // update affordance (see restoreCompletionMarker).
        await restoreCompletionMarker();
        throw new Error(
          `Refusing to sync "${modelName}": removing ${pruneList.join(', ')} would leave no loadable checkpoint ` +
            `(missing ${incompleteReason}). ` +
            `The installed directory is unchanged.`,
        );
      }
    } else if (args.complete === true || (previousCompletion === null && assetsRepo !== undefined)) {
      const incompleteReason = await findIncompletePreflightReason({
        outputDir,
        modelName,
        accessToken: HUGGINGFACE_TOKEN,
        revision: remoteSha ?? undefined,
        surviving: certified,
        pruneList,
        allRemotePaths: remotePaths,
        remoteConfig,
        isGlobRun,
        isComplete: args.complete === true,
      });
      if (incompleteReason !== null) {
        // The refusal cannot leave what it downloaded: a markerless directory
        // of loadable weights reads as a PRESENT but foreign install — the
        // dashboard renders a disabled card it is not allowed to repair. When
        // nothing predates this run (the directory is new, or was empty), the
        // honest "nothing was published" is removing it; a pre-existing
        // markerless directory keeps its files, which are the user's to mix.
        await restoreCompletionMarker();
        if (previousCompletion === null && existingTopLevelFiles.length === 0) {
          await rm(outputDir, { recursive: true, force: true });
        }
        throw new Error(
          `Refusing to certify "${modelName}": the selection has no ${incompleteReason}` +
            `${assetsRepo !== undefined ? ` (the repository provides none and "${assetsRepo}" provides none)` : ''}. ` +
            `Nothing was published.`,
        );
      }
    }
  }

  // Check for DFlash draft ambiguity against the full post-download file set
  // (newly selected/planned files combined with surviving on-disk drafts that
  // will not be pruned), covering both selected targets and any surviving
  // already-installed targets in directories touched by planned drafts (e.g.
  // draft-only `-g "dflash/*"` runs where `ggufTargets` is empty).
  const plannedPaths = filesToDownload.map((file) => file.path);
  let museTargetGeometry = parseMuseTargetGeometryFromConfig(remoteConfig);
  const hasMuseDraftCheck =
    (ggufArchitectures?.includes('muse-glimmer') ?? false) ||
    plannedPaths.some((path) => isGgufDraftName(basename(path)));
  if (
    museTargetGeometry === null &&
    hasMuseDraftCheck &&
    assetsRepo !== undefined &&
    sidecarPlan !== null &&
    sidecarPlan.candidates.some((file) => file.path === 'config.json')
  ) {
    museTargetGeometry = await fetchRemoteMuseTargetGeometry(
      assetsRepo,
      HUGGINGFACE_TOKEN,
      sidecarPlan.revision ?? undefined,
    );
  }
  const postDownloadDraftConflicts = await findPostDownloadGgufDraftConflicts({
    outputDir,
    selectedTargets: ggufTargets,
    selectedArchitectures: ggufArchitectures,
    plannedPaths,
    pruneList,
    targetGeometry: museTargetGeometry,
  });
  if (postDownloadDraftConflicts.length > 0) {
    const details = postDownloadDraftConflicts.map(({ weight, tied }) => `${weight} (${tied.join(', ')})`).join('; ');
    await restoreCompletionMarker();
    throw new Error(
      `Refusing to download ambiguous DFlash drafts for ${details}: the target directory would contain multiple equally-ranked drafts. Remove the conflicting draft or narrow the -g glob.`,
    );
  }

  // Show what will be downloaded
  if (globPatterns?.length) {
    console.log(`Matched ${filesToDownload.length} file(s):`);
    for (const f of filesToDownload) {
      const projectorWeight = projectorOf.get(f.path);
      const draftWeight = draftOf.get(f.path);
      const suffix =
        projectorWeight !== undefined
          ? `, vision projector for ${projectorWeight}`
          : draftWeight !== undefined
            ? `, DFlash draft for ${draftWeight}`
            : '';
      console.log(`  ${f.path} (${formatBytes(f.size)})${suffix}`);
    }
    console.log('');
  }

  const sizeStr = formatBytes(totalSize);
  console.log(`Downloading ${filesToDownload.length} file(s) (~${sizeStr})...\n`);

  const weightFiles: string[] = [];

  const total = filesToDownload.length;
  for (let i = 0; i < total; i++) {
    const file = filesToDownload[i];
    const fileSizeStr = file.size ? formatBytes(file.size) : '';
    const destPath = join(outputDir, file.path);
    // Cheap size gate normally; full content hash when local files might be
    // stale (marker missing/stale or --force) — a re-uploaded repo can keep
    // identical file sizes, which only the hash catches.
    const alreadyPresent = verifyContent
      ? await fileUpToDate(destPath, file)
      : isLocalCopyComplete(destPath, file.size) &&
        (file.path !== 'tekken.json' || isValidTekkenJson(outputDir)) &&
        (!isAlignmentTokenizerPath(file.path) || isValidAlignmentTokenizerJson(outputDir, file.path));
    if (alreadyPresent) {
      console.log(
        `  [${i + 1}/${total}] ${file.path}${fileSizeStr ? ` (${fileSizeStr})` : ''} — already present, skipping copy`,
      );
    } else {
      console.log(`  [${i + 1}/${total}] ${file.path}${fileSizeStr ? ` (${fileSizeStr})` : ''}...`);
      const snapshotPath = await withRetries(file.path, () =>
        downloadFileToCacheDir({
          repo: { type: 'model', name: modelName },
          path: file.path,
          cacheDir,
          accessToken: HUGGINGFACE_TOKEN,
          revision: remoteSha ?? undefined,
        }),
      );
      await ensureDir(dirname(destPath));
      await replaceWithCopy(snapshotPath, destPath);
    }
    if (file.path.endsWith('.safetensors') || file.path.endsWith('.pdiparams')) {
      weightFiles.push(file.path);
    } else if (file.path.endsWith('.gguf') && !isGgufCompanionName(basename(file.path))) {
      // A companion (mmproj/imatrix/dflash/draft) is never the payload: a
      // selection of only a projector must not finalize a marker — the same
      // rule the dashboard's publish gate applies.
      weightFiles.push(file.path);
    }
  }

  // Sidecars land before the prune/marker step so the certified directory is
  // exactly what the loader will open: GGUF weights plus the base-model
  // tokenizer files the runtime needs (see ASSET_SIDECAR_CANDIDATES). The
  // selection was already resolved in the preflight — this only applies it.
  if (assetsRepo !== undefined && sidecarPlan !== null) {
    const topUp = await fetchAssetSidecars({
      assetsRepo,
      outputDir,
      cacheDir,
      accessToken: HUGGINGFACE_TOKEN,
      plan: sidecarPlan,
    });
    // Record the pair only when the revision resolved: an unresolved source is
    // unknown provenance, and an empty string would compare unequal forever.
    // (`topUp.ensured` needs no variable here: it is always the full plan —
    // `plannedSidecars` — and finalization consumed that set in the preflight.)
    sidecarSource = topUp.revision !== null ? { repo: topUp.repo, revision: topUp.revision } : null;
  }

  // Prune + marker write, invoked ONLY from a SUCCESS path. Pruning any
  // earlier could destroy the only working copy: if upstream restructures
  // the recursive download/verification must finish before old artifacts are
  // removed.
  const finalizeSync = async (): Promise<void> => {
    if (remoteSha === null) return; // nothing trustworthy to pin — legacy run
    const remotePaths = allFiles.map((f) => f.path);
    const remaining = pruneList.length > 0 ? certified.filter((file) => !pruneList.includes(file)) : certified;
    // `pruneList`/`certified` were computed in the preflight, BEFORE the
    // download loop and the sidecar fetch wrote anything — and the on-disk
    // check below additionally validates freshly downloaded index/config files
    // BEFORE any file in `pruneList` is deleted or a completion marker written.
    if (pruneList.length > 0) {
      const reason = !hasModelConfig(remaining)
        ? 'config.json (or params.json + tekken.json)'
        : !remaining.some(isLoadableWeightFile)
          ? 'model weights'
          : findIncompleteOnDiskReason({
              outputDir,
              surviving: remaining,
              pruneList,
              allRemotePaths: remotePaths,
              enforceCertifiedShardMembership: fullSemantics,
            });
      if (reason !== null) {
        await restoreCompletionMarker();
        throw new Error(
          `Refusing to sync "${modelName}": removing ${pruneList.join(', ')} would leave no loadable checkpoint ` +
            `(missing ${reason}). ` +
            `The installed directory is unchanged.`,
        );
      }
    } else if (args.complete === true || (previousCompletion === null && assetsRepo !== undefined)) {
      const reason = !hasModelConfig(certified)
        ? 'config.json (or params.json + tekken.json)'
        : !certified.some(isLoadableWeightFile)
          ? 'model weights'
          : findIncompleteOnDiskReason({
              outputDir,
              surviving: certified,
              pruneList,
              allRemotePaths: remotePaths,
              enforceCertifiedShardMembership: fullSemantics,
            });
      if (reason !== null) {
        await restoreCompletionMarker();
        if (previousCompletion === null && existingTopLevelFiles.length === 0) {
          await rm(outputDir, { recursive: true, force: true });
        }
        throw new Error(
          `Refusing to certify "${modelName}": the selection has no ${reason}` +
            `${assetsRepo !== undefined ? ` (the repository provides none and "${assetsRepo}" provides none)` : ''}. ` +
            `Nothing was published.`,
        );
      }
    } else {
      const reason = findIncompleteOnDiskReason({
        outputDir,
        surviving: remaining,
        pruneList,
        allRemotePaths: remotePaths,
        enforceCertifiedShardMembership: fullSemantics,
      });
      if (reason !== null) {
        throw new Error(`Refusing to certify "${modelName}": checkpoint is incomplete (missing ${reason}).`);
      }
    }
    const installedConfig = existsSync(join(outputDir, 'config.json'))
      ? (JSON.parse(readFileSync(join(outputDir, 'config.json'), 'utf8')) as { model_type?: unknown })
      : {};
    // Verify the layout that will remain BEFORE deleting old weights. Exclude
    // obsolete single files so they cannot hide missing replacement shards.
    if (
      ttsComponents(installedConfig).length &&
      !isModelAlreadyDownloaded(outputDir, readdirSync(outputDir), new Set(pruneList))
    ) {
      throw new Error(
        'Composite model is incomplete: root and every declared component must contain all indexed weight shards',
      );
    }
    for (const rel of pruneList) {
      console.log(`  Removing ${rel} (no longer in the upstream repo)`);
      // A stale standard weight can take precedence over the newly downloaded
      // layout. If removal fails, abort before certifying this revision.
      await rm(join(outputDir, rel), { force: true });
    }
    await writeCompletion(outputDir, {
      repo: modelName,
      revision: markerRevisionToClaim(previousCompletion, remoteSha, !fullSemantics),
      // The set the guard above validated (primary selection AND sidecars: a
      // mandatory tokenizer that vanishes later must invalidate the marker).
      files: certified,
      scope: isGlobRun && !args.complete ? 'partial' : 'full',
      // Provenance for update discovery, same as the dashboard's marker: a
      // tokenizer fix in the base repo moves nothing in the primary repo.
      // This run's source wins; otherwise CARRY the previous marker's — a plain
      // re-sync that passed no --assets-repo touched nothing there, and erasing
      // the pair would silently disable update discovery for the install.
      ...(sidecarSource !== null
        ? { assetsRepo: sidecarSource.repo, assetsRevision: sidecarSource.revision }
        : previousCompletion?.assetsRepo !== undefined
          ? { assetsRepo: previousCompletion.assetsRepo, assetsRevision: previousCompletion.assetsRevision }
          : {}),
      completedAt: new Date().toISOString(),
      ...(previousCompletion?.adopted !== undefined ? { adopted: previousCompletion.adopted } : {}),
      ...(previousCompletion?.located !== undefined ? { located: previousCompletion.located } : {}),
    });
  };

  // For GGUF downloads, skip strict verification (no config.json required in GGUF repos)
  const hasGgufFiles = weightFiles.some((f) => f.endsWith('.gguf'));
  if (hasGgufFiles) {
    await finalizeSync();
    console.log(`\nDownload complete! ${weightFiles.length} file(s) saved to ${outputDir}\n`);
    for (const line of await ggufNextSteps(outputDir, weightFiles)) console.log(line);
    console.log('');
  } else if (weightFiles.length === 0 && globPatterns?.length) {
    if (filesToDownload.length === 0) {
      console.error(`\nNo files matched the glob pattern(s): ${globPatterns.join(', ')}`);
      console.error('Check the pattern and available files in the repository.');
      process.exit(1);
    }
    // Glob filter matched non-weight files (e.g. imatrix, calibration data, or
    // a companion-only projection when the real target is missing upstream).
    // Skip model verification — and leave no completion marker: a marker is
    // what makes a directory an INSTALL, and a selection with no model weights
    // is not one. Certifying it would let the dashboard present a directory
    // nothing can load. For an EXISTING install the found marker is restored
    // instead: this run certified nothing, so the directory keeps its last
    // valid certification rather than a downgrade that reads as uninstalled.
    await restoreCompletionMarker();
    console.warn('  No model weights in the selection — nothing was certified as installed.');
    console.log(`\nDownload complete! ${filesToDownload.length} non-weight file(s) saved to ${outputDir}\n`);
  } else {
    console.log(`Format: Base model (needs MLX conversion)`);
    console.log('Note: After download, convert to MLX format:');
    console.log(`    mlx convert --input ${outputDir} --output ${outputDir}-mlx-bf16\n`);

    const hasHfConfigInDownload = filesToDownload.some((file) => file.path === 'config.json');
    const requiredFiles = filesToDownload.filter(
      (file) =>
        file.path === 'tiktoken.model' ||
        isCompatTokenizerPath(file.path) ||
        file.path === 'tekken.json' ||
        (!hasHfConfigInDownload && file.path === 'params.json'),
    );
    const pruneSet = new Set(pruneList);
    const certifiedSet =
      remoteSha !== null && fullSemantics ? new Set(certified.filter((file) => !pruneSet.has(file))) : undefined;
    const success = await verifyDownload(outputDir, weightFiles, requiredFiles, { pruneSet, certifiedSet });
    if (success) {
      await finalizeSync();
      console.log('\nModel downloaded successfully!\n');
    } else {
      console.error('\nDownload incomplete. Please try again.\n');
      process.exit(1);
    }
  }
}
