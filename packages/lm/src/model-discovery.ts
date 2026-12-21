/** Shared, native-free discovery of local chat checkpoints. */

import { constants, type Dirent } from 'node:fs';
import { lstat, open, readdir, realpath, stat } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';

import type { ChatConfig } from '@mlx-node/core';

import { isDraftOnlyConfig, isDraftOnlyDirectory } from './draft-companion.js';
import {
  matchFamily,
  launchPresetFor,
  familyTraitsFor,
  NON_GENERATIVE_FAMILY_IDS,
  familyDataFor,
  hasMuseGlimmer15ReasoningEffortTemplate,
  MUSE_GLIMMER_15_SAMPLING_DEFAULTS,
  reasoningEffortsFor,
  type FamilyTraits,
  type LaunchPreset,
  type ModelType,
} from './family-data.js';
import { isValidGgufSplitPart, readStandaloneQwen4EngramMetadata, type GgufQwen4PleMetadata } from './gguf-metadata.js';
import {
  ggufSplitPartNames,
  ggufSplitPrefixPartNames,
  isBonsaiPq2GgufName,
  isGgufCompanionName,
  isGgufEngramName,
  isGgufProjectorName,
  isQwen35XlGgufName,
  parseGgufFileName,
  pickGgufProjector,
} from './gguf-name.js';
import {
  detectModelType,
  ggufArchitectureModelType,
  ggufHeaderModelType,
  readDirectoryChatTemplate,
  readGgufDiscoveryMetadata,
  readModelConfig,
  resolveClef2SidecarDir,
  type GgufDiscoveryMetadata,
} from './model-detection.js';
import {
  folderVariant,
  ggufNames,
  ggufVariant,
  settleVariants,
  type ModelFormat,
  type ModelVariantName,
} from './model-variant.js';

export {
  ggufProjectorChecksParent,
  ggufSplitPartNames,
  ggufSplitPrefixPartNames,
  isGgufCompanionName,
  isGgufEngramName,
  isGgufProjectorName,
  parseGgufFileName,
  pickGgufEngramName,
  pickGgufProjector,
  type GgufFileName,
  type GgufProjectorChoice,
} from './gguf-name.js';
export type { ModelFormat } from './model-variant.js';

/** Native-free inventory shared by the agent, setup UI, and inference host. */
export interface LocalChatModel {
  name: string;
  path: string;
  modelType: ModelType;
  preset: LaunchPreset;
  traits: FamilyTraits;
  contextWindow: number;
  supportsImages: boolean;
  /** The model without its packaging: `Qwen3.8-Flash-Next`. Equal strings mean one model. */
  base: string;
  /** The build of that model: `UD-Q4_K_XL`, `MXFP4 Unsloth`, `BF16`. Unique inside one base. Never empty. */
  variant: string;
  format: ModelFormat;
}

interface DiscoveryMetadata {
  contextWindow: number;
  supportsImages: boolean;
  draftOnly: boolean;
  /** The parsed `config.json`; undefined when it could not be read. */
  config: unknown;
}

// Match the native loaders' primary files/shards (including Mistral-native
// `consolidated*.safetensors`). A draft or projector SafeTensors file beside a
// GGUF is not a converted target checkpoint.
function isPrimarySafetensorsName(name: string): boolean {
  if (name === 'model.safetensors' || name === 'weights.safetensors' || name === 'consolidated.safetensors') {
    return true;
  }
  const suffix = '.safetensors';
  if (!name.endsWith(suffix)) return false;
  let prefix: string;
  if (name.startsWith('model.safetensors-')) prefix = 'model.safetensors-';
  else if (name.startsWith('model-')) prefix = 'model-';
  else if (name.startsWith('consolidated.safetensors-')) prefix = 'consolidated.safetensors-';
  else if (name.startsWith('consolidated-')) prefix = 'consolidated-';
  else return false;
  const middle = name.slice(prefix.length, name.length - suffix.length);
  const of = middle.indexOf('-of-', 1);
  return of > 0 && of + '-of-'.length < middle.length;
}

/**
 * The parts of a split GGUF name `STEM-0000K-of-0000N.gguf` (any `.gguf`
 * case; K and N five digits, 1 <= K <= N <= 1024), or null.
 */
export function ggufSplitPart(name: string): { stem: string; part: number; total: number } | null {
  if (name.length < 5 || name.slice(-5).toLowerCase() !== '.gguf') return null;
  const base = name.slice(0, -5);
  const digits = (text: string): number | null => {
    if (text.length !== 5) return null;
    for (const ch of text) if (ch < '0' || ch > '9') return null;
    return Number(text);
  };
  const of = base.lastIndexOf('-of-');
  if (of < 0) return null;
  const total = digits(base.slice(of + 4));
  const dash = base.lastIndexOf('-', of - 1);
  if (total === null || dash < 0) return null;
  const part = digits(base.slice(dash + 1, of));
  if (part === null || part < 1 || total > 1024 || part > total) return null;
  return { stem: base.slice(0, dash), part, total };
}

function supportedGgufName(name: string, modelType: ModelType): boolean {
  const policy = familyDataFor(modelType)?.ggufDiscovery;
  if (!policy || isGgufCompanionName(name)) return false;
  const split = parseGgufFileName(name);
  if (split !== undefined && (split.ordinal !== 1 || split.shards !== 1)) {
    const { ordinal, shards } = split;
    if (ordinal !== 1 || shards < 1 || shards > 1024 || (shards > 1 && !policy.split)) return false;
  }
  const whole = split === undefined ? name : `${split.stem}.gguf`;
  if (modelType === 'qwen3_5' && isBonsaiPq2GgufName(whole)) return true;
  return policy.variants === 'all' || isQwen35XlGgufName(whole);
}

/**
 * The family discovery lists the GGUF file `name` under when no `config.json` sits beside it and its header carries
 * `header` (either a raw `general.architecture` string or parsed {@link GgufDiscoveryMetadata}): the family of that
 * header, when its GGUF discovery needs no asset files and admits the name. `undefined` when discovery skips such a
 * file (including legacy non-dense `qwen3` headers rejected by the native dense Qwen3 loader).
 */
export function bareGgufFamily(
  name: string,
  header: string | Pick<GgufDiscoveryMetadata, 'architecture' | 'isQwen3NonDense'>,
): ModelType | undefined {
  const modelType = typeof header === 'string' ? ggufArchitectureModelType(header) : ggufHeaderModelType(header);
  if (modelType === undefined || familyDataFor(modelType)?.ggufDiscovery?.requiresAssets) return undefined;
  return supportedGgufName(name, modelType) ? modelType : undefined;
}

async function hasRegularFile(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isFile();
  } catch {
    return false;
  }
}

async function hasPath(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

/**
 * Match native `crates/mlx-core/src/models/clef/tokenizer.rs::load` precedence:
 * 1. When `tiktoken.model` exists (even beside `tokenizer.json`), native loads it
 *    and requires both `tiktoken.model` and `tokenizer_config.json` to be regular files.
 * 2. Otherwise, `tokenizer.json` alone suffices.
 * 3. Otherwise, `MLX_CLEF2_TIKTOKEN_PATH` plus `tokenizer_config.json` are required.
 */
async function hasClef2Tokenizer(dir: string): Promise<boolean> {
  const tiktokenPath = join(dir, 'tiktoken.model');
  if (await hasPath(tiktokenPath)) {
    return (await hasRegularFile(tiktokenPath)) && (await hasRegularFile(join(dir, 'tokenizer_config.json')));
  }
  if (await hasRegularFile(join(dir, 'tokenizer.json'))) return true;
  const envPath = process.env.MLX_CLEF2_TIKTOKEN_PATH;
  return (
    Boolean(envPath) && (await hasRegularFile(envPath!)) && (await hasRegularFile(join(dir, 'tokenizer_config.json')))
  );
}

/**
 * Parse a split shard-1 filename with literal lowercase `-00001-of-<shards:05>`
 * and return shard 2's expected stem (`<prefix>-00002-of-<shards:05>`), matching
 * native `qwen4_exp::clef::split_shard2_stem` (`crates/mlx-core/src/models/qwen4_exp/clef.rs`).
 */
function clef2SplitShard2Stem(fileName: string): string | undefined {
  const parsed = parseGgufFileName(fileName);
  if (parsed === undefined || parsed.ordinal !== 1 || parsed.shards < 2 || parsed.shards > 1024) return undefined;
  const base = fileName.slice(0, -'.gguf'.length);
  const suffix = `-00001-of-${String(parsed.shards).padStart(5, '0')}`;
  if (!base.endsWith(suffix) || base.length <= suffix.length) return undefined;
  return `${base.slice(0, -suffix.length)}-00002-of-${String(parsed.shards).padStart(5, '0')}`;
}

async function hasDirectory(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory();
  } catch {
    return false;
  }
}

async function boundedParentDir(dir: string, modelsDirReal: string): Promise<string | undefined> {
  const parent = dirname(dir);
  if (parent === dir) return undefined;
  const parentReal = await realpath(parent).catch(() => undefined);
  if (parentReal === undefined || isSameOrAncestorPath(parentReal, modelsDirReal)) return undefined;
  return parentReal;
}

async function hasRegularGgufStemInDir(dir: string, expectedStem: string): Promise<boolean> {
  let entries: Dirent[];
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return false;
  }
  for (const entry of entries) {
    if (!entry.name.toLowerCase().endsWith('.gguf')) continue;
    if (entry.name.slice(0, -'.gguf'.length) !== expectedStem) continue;
    if ((await resolveDirentKind(dir, entry)) === 'file') return true;
  }
  return false;
}

/**
 * Mirror native `discover_qwen4_engram_sidecar` (`crates/mlx-core/src/utils/gguf.rs`):
 * search deduplicated `engram/` directories in order, validate candidate
 * `*engram*.gguf_file` headers/bounds/shape against shard 1's PLE metadata,
 * deduplicate by canonical path, and fail closed on same-tier dtype ties.
 */
async function hasValidStandaloneQwen4Engram(
  searchDirs: readonly (string | undefined)[],
  ple: GgufQwen4PleMetadata,
): Promise<boolean> {
  const maxRows = ple.minRows + 4096;
  const seenDirs = new Set<string>();
  for (const candidateDir of searchDirs) {
    if (candidateDir === undefined) continue;
    let canonicalDir: string;
    try {
      canonicalDir = await realpath(candidateDir);
    } catch {
      continue;
    }
    if (seenDirs.has(canonicalDir)) continue;
    seenDirs.add(canonicalDir);

    const engramDir = join(canonicalDir, 'engram');
    let entries: Dirent[];
    try {
      entries = await readdir(engramDir, { withFileTypes: true });
    } catch {
      continue;
    }

    const validByCanonical = new Map<string, number>();
    for (const entry of entries) {
      if (!isGgufEngramName(entry.name) || (await resolveDirentKind(engramDir, entry)) !== 'file') continue;
      const entryPath = join(engramDir, entry.name);
      let canonicalEntry: string;
      try {
        canonicalEntry = await realpath(entryPath);
      } catch {
        continue;
      }
      if (validByCanonical.has(canonicalEntry)) continue;
      const engram = await readStandaloneQwen4EngramMetadata(canonicalEntry);
      if (engram === undefined) continue;
      if (engram.width !== ple.width || engram.rows < ple.minRows || engram.rows > maxRows) continue;
      validByCanonical.set(canonicalEntry, engram.dtypeTier);
    }

    if (validByCanonical.size === 0) continue;
    if (validByCanonical.size === 1) return true;
    let bestTier = Number.POSITIVE_INFINITY;
    let bestCount = 0;
    for (const tier of validByCanonical.values()) {
      if (tier < bestTier) {
        bestTier = tier;
        bestCount = 1;
      } else if (tier === bestTier) {
        bestCount += 1;
      }
    }
    return bestCount === 1;
  }
  return false;
}

/**
 * Verify that a Clef-2 GGUF's declared split set is complete before publishing it,
 * mirroring native `qwen4_exp::clef::resolve_weight_target` + `Store::open`
 * (`resolve_gguf_shards` / `resolve_gguf_shards_missing_last` + `discover_qwen4_engram_sidecar`).
 */
async function hasCompleteClef2GgufSplitSet(opts: {
  path: string;
  canonical: string;
  metadataRoot: string;
  assetsRoot: string;
  name: string;
  variantFolder: string | undefined;
  modelsDirReal: string;
  ggufMetadata: GgufDiscoveryMetadata;
}): Promise<boolean> {
  const { path, canonical, metadataRoot, assetsRoot, name, variantFolder, modelsDirReal, ggufMetadata } = opts;
  const headerSplitCount = ggufMetadata.splitCount;
  if (headerSplitCount !== undefined && (headerSplitCount === 0 || headerSplitCount > 1024)) return false;
  if (ggufMetadata.splitNo !== undefined && ggufMetadata.splitNo !== 0) return false;

  const logicalParsed = parseGgufFileName(name);
  const canonicalName = basename(canonical);
  const canonicalParsed = parseGgufFileName(canonicalName);
  const declaredSplitCount =
    headerSplitCount !== undefined && headerSplitCount > 1
      ? headerSplitCount
      : logicalParsed !== undefined && logicalParsed.shards > 1
        ? logicalParsed.shards
        : canonicalParsed !== undefined && canonicalParsed.shards > 1
          ? canonicalParsed.shards
          : 1;
  if (declaredSplitCount <= 1) return true;

  const logicalParent = variantFolder !== undefined ? await boundedParentDir(metadataRoot, modelsDirReal) : undefined;
  const canonicalParent = await boundedParentDir(assetsRoot, modelsDirReal);
  const hasEngramDirIn = async (dirs: readonly (string | undefined)[]): Promise<boolean> => {
    for (const dir of dirs) {
      if (dir !== undefined && (await hasDirectory(join(dir, 'engram')))) return true;
    }
    return false;
  };

  let useCanonical = false;
  if (path !== canonical) {
    const localShard2Stem = clef2SplitShard2Stem(name);
    const localClaimed =
      localShard2Stem !== undefined &&
      ((await hasRegularGgufStemInDir(metadataRoot, localShard2Stem)) ||
        (await hasEngramDirIn([metadataRoot, logicalParent])));
    if (!localClaimed) {
      const canonShard2Stem = clef2SplitShard2Stem(canonicalName);
      if (
        canonShard2Stem !== undefined &&
        ((await hasRegularGgufStemInDir(assetsRoot, canonShard2Stem)) ||
          (await hasEngramDirIn([assetsRoot, canonicalParent])))
      ) {
        useCanonical = true;
      }
    }
  }

  const targetDir = useCanonical ? assetsRoot : metadataRoot;
  const targetName = useCanonical ? canonicalName : name;
  const targetParsed = parseGgufFileName(targetName);
  if (targetParsed === undefined || targetParsed.ordinal !== 1 || targetParsed.shards !== declaredSplitCount) {
    return false;
  }

  let dirEntries: Dirent[];
  try {
    dirEntries = await readdir(targetDir, { withFileTypes: true });
  } catch {
    return false;
  }
  const entryKinds = await Promise.all(dirEntries.map((entry) => resolveDirentKind(targetDir, entry)));
  const ggufNamesInDir: string[] = [];
  const regularGgufFiles = new Set<string>();
  for (let index = 0; index < dirEntries.length; index++) {
    const entryName = dirEntries[index]!.name;
    if (!entryName.toLowerCase().endsWith('.gguf')) continue;
    ggufNamesInDir.push(entryName);
    if (entryKinds[index] === 'file') regularGgufFiles.add(entryName);
  }

  const fullParts = ggufSplitPartNames(targetName, ggufNamesInDir);
  if (fullParts !== undefined && fullParts.length === declaredSplitCount) {
    if (!fullParts.every((part) => regularGgufFiles.has(part))) return false;
    for (let idx = 1; idx < fullParts.length; idx++) {
      if (!(await isValidGgufSplitPart(join(targetDir, fullParts[idx]!), idx, declaredSplitCount))) {
        return false;
      }
    }
    return true;
  }

  const prefixParts = ggufSplitPrefixPartNames(targetName, ggufNamesInDir);
  if (
    prefixParts === undefined ||
    prefixParts.length !== declaredSplitCount - 1 ||
    !prefixParts.every((part) => regularGgufFiles.has(part))
  ) {
    return false;
  }
  for (let idx = 1; idx < prefixParts.length; idx++) {
    if (!(await isValidGgufSplitPart(join(targetDir, prefixParts[idx]!), idx, declaredSplitCount))) {
      return false;
    }
  }

  if (ggufMetadata.hasPerLayerTokenEmbd === true || ggufMetadata.qwen4Ple === undefined) {
    return false;
  }

  const engramDirs = useCanonical
    ? [assetsRoot, canonicalParent]
    : [metadataRoot, logicalParent, assetsRoot, canonicalParent];
  return await hasValidStandaloneQwen4Engram(engramDirs, ggufMetadata.qwen4Ple);
}

async function hasGgufAssets(modelDir: string, onIoFailure?: (error: unknown) => void): Promise<boolean> {
  try {
    const assets = await Promise.all(['config.json', 'tokenizer.json'].map((name) => stat(join(modelDir, name))));
    return assets.every((asset) => asset.isFile());
  } catch (error) {
    onIoFailure?.(error);
    return false;
  }
}

interface ModelFileInventory {
  files: string[];
  targetGgufs: string[];
  hasGguf: boolean;
  hasPrimarySafetensors: boolean;
  hasDeadPrimarySafetensors: boolean;
  /** A link named like weights (`.gguf`, `.safetensors`) whose target cannot be reached: a disk that is away. */
  hasDeadWeightLink: boolean;
  /** I/O error encountered while probing `model.safetensors.index.json`, reported without hiding independent GGUFs. */
  indexError?: unknown;
}

/**
 * Resolve a `readdir(withFileTypes)` entry to the kind of object it POINTS AT.
 *
 * `Dirent.isFile()` / `isDirectory()` reflect the directory entry itself, so
 * both return `false` for a symlink — symlinked models and GGUFs were
 * silently invisible to discovery. For links we `stat()` (follows the
 * target) instead of `lstat()`: discovery must classify the object the
 * loader will actually open. A dangling or unreadable link resolves to
 * `'other'` (skipped, same as sockets/fifos — a broken link admits
 * nothing) and non-symlink entries keep their `Dirent` answer unchanged.
 */
export async function resolveDirentKind(dir: string, entry: Dirent): Promise<'file' | 'dir' | 'other'> {
  if (!entry.isSymbolicLink()) {
    if (entry.isFile()) return 'file';
    if (entry.isDirectory()) return 'dir';
    return 'other';
  }
  try {
    const resolved = await stat(join(dir, entry.name));
    if (resolved.isFile()) return 'file';
    if (resolved.isDirectory()) return 'dir';
    return 'other';
  } catch {
    return 'other';
  }
}

async function modelFileInventory(modelDir: string): Promise<ModelFileInventory> {
  const entries = await readdir(modelDir, { withFileTypes: true });
  const kinds = await Promise.all(entries.map((entry) => resolveDirentKind(modelDir, entry)));
  const files = entries.filter((_, index) => kinds[index] === 'file').map((entry) => entry.name);
  const isWeightName = (name: string): boolean => {
    const lower = name.toLowerCase();
    return lower.endsWith('.gguf') || lower.endsWith('.safetensors');
  };
  const deadWeightLinks = entries
    .filter((entry, index) => entry.isSymbolicLink() && kinds[index] === 'other' && isWeightName(entry.name))
    .map((entry) => entry.name);
  // A split set or a safetensors checkpoint with one part away cannot load: none of its live parts is a target.
  const deadSplitPart = (name: string): boolean => {
    const split = ggufSplitPart(name);
    return (
      split !== null &&
      deadWeightLinks.some((dead) => {
        const part = ggufSplitPart(dead);
        return part !== null && part.stem === split.stem && part.total === split.total;
      })
    );
  };
  const deadPrimarySafetensors = deadWeightLinks.some(isPrimarySafetensorsName);
  const primarySafetensors = deadPrimarySafetensors ? [] : files.filter(isPrimarySafetensorsName).sort();
  let hasIndexedSafetensors = false;
  let indexError: unknown;
  const indexFileName = files.includes('model.safetensors.index.json')
    ? 'model.safetensors.index.json'
    : files.includes('consolidated.safetensors.index.json')
      ? 'consolidated.safetensors.index.json'
      : undefined;
  if (primarySafetensors.length === 0 && indexFileName !== undefined) {
    try {
      hasIndexedSafetensors = (await resolveIndexedSafetensorsShards(modelDir, indexFileName)) !== null;
    } catch (err) {
      indexError = err;
    }
  }
  return {
    files,
    targetGgufs: files
      .filter((name) => name.toLowerCase().endsWith('.gguf') && !isGgufCompanionName(name) && !deadSplitPart(name))
      .sort(),
    hasGguf: files.some((name) => name.toLowerCase().endsWith('.gguf')),
    hasPrimarySafetensors: primarySafetensors.length > 0 || hasIndexedSafetensors,
    hasDeadPrimarySafetensors: deadPrimarySafetensors,
    hasDeadWeightLink: deadWeightLinks.length > 0,
    ...(indexError !== undefined ? { indexError } : {}),
  };
}

function positiveInteger(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.floor(value) : undefined;
}

function nonEmptyRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value) && Object.keys(value).length > 0;
}

const MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024;
const MAX_NEMOCHONK_INDEX_BYTES = 64 * 1024 * 1024;
const MAX_TEKKEN_JSON_BYTES = 128 * 1024 * 1024;
const TEKKEN_VALIDATION_CACHE_MAX = 64;
const tekkenValidationCache = new Map<string, { stamp: string; valid: boolean }>();

function isSafeRelativeShardPath(relPath: string): boolean {
  if (relPath.length === 0 || relPath.includes('\\') || relPath.includes('\0') || relPath.startsWith('/')) {
    return false;
  }
  if (
    relPath.length >= 2 &&
    relPath[1] === ':' &&
    ((relPath[0]! >= 'a' && relPath[0]! <= 'z') || (relPath[0]! >= 'A' && relPath[0]! <= 'Z'))
  ) {
    return false;
  }
  for (const segment of relPath.split('/')) {
    if (segment === '' || segment === '.' || segment === '..') return false;
  }
  return true;
}

const NEMOCHONK_SINGLE_WEIGHT_NAMES = new Set(['consolidated.safetensors', 'model.safetensors', 'weights.safetensors']);

const NEMOCHONK_SPLIT_SHARD_PREFIXES = [
  'consolidated.safetensors',
  'consolidated',
  'model.safetensors',
  'model',
] as const;

export interface NemoChonkSplitShard {
  prefix: string;
  index: number;
  total: number;
  width: number;
}

export interface NemoChonkSplitShardGroup {
  prefix: string;
  total: number;
  width: number;
  complete: boolean;
  /** Matched shard filenames (in shard order `1..=total` when `complete` is true). */
  files: string[];
}

function parseAsciiDecimal(text: string): number | null {
  if (text.length === 0) return null;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code < 0x30 || code > 0x39) return null;
  }
  const value = Number(text);
  return Number.isSafeInteger(value) ? value : null;
}

export function isNemoChonkSingleWeightName(name: string): boolean {
  return NEMOCHONK_SINGLE_WEIGHT_NAMES.has(name);
}

/**
 * Plain hand-written parser (no regex) for unindexed HF/Mistral split shard names
 * `<prefix>-<idx>-of-<total>.safetensors`. Verifies `total >= 1`, `1 <= idx <= total`,
 * and equal zero-padded ASCII digit width for `<idx>` and `<total>`.
 */
export function parseNemoChonkSplitShard(name: string): NemoChonkSplitShard | null {
  const suffix = '.safetensors';
  if (!name.endsWith(suffix)) return null;

  let prefix: string | undefined;
  for (const candidate of NEMOCHONK_SPLIT_SHARD_PREFIXES) {
    if (name.startsWith(`${candidate}-`)) {
      prefix = candidate;
      break;
    }
  }
  if (prefix === undefined) return null;

  const middle = name.slice(prefix.length + 1, name.length - suffix.length);
  const ofIdx = middle.indexOf('-of-');
  if (ofIdx <= 0) return null;

  const idxStr = middle.slice(0, ofIdx);
  const totalStr = middle.slice(ofIdx + 4);
  if (idxStr.length === 0 || idxStr.length !== totalStr.length) return null;

  const index = parseAsciiDecimal(idxStr);
  const total = parseAsciiDecimal(totalStr);
  if (index === null || total === null || total < 1 || index < 1 || index > total) return null;

  return { prefix, index, total, width: idxStr.length };
}

/**
 * Group numbered split shard filenames by `(prefix, width, total)`.
 * A group is complete only when every shard `1..=total` is present.
 */
export function collectNemoChonkSplitShardGroups(fileNames: readonly string[]): NemoChonkSplitShardGroup[] {
  const groups = new Map<string, { prefix: string; total: number; width: number; byIndex: Map<number, string> }>();
  for (const name of fileNames) {
    const parsed = parseNemoChonkSplitShard(name);
    if (parsed === null) continue;
    const key = `${parsed.prefix}\0${parsed.width}\0${parsed.total}`;
    let group = groups.get(key);
    if (group === undefined) {
      group = { prefix: parsed.prefix, total: parsed.total, width: parsed.width, byIndex: new Map() };
      groups.set(key, group);
    }
    group.byIndex.set(parsed.index, name);
  }
  const out: NemoChonkSplitShardGroup[] = [];
  for (const group of groups.values()) {
    if (group.byIndex.size === group.total) {
      const ordered: string[] = [];
      let complete = true;
      for (let idx = 1; idx <= group.total; idx++) {
        const fileName = group.byIndex.get(idx);
        if (fileName === undefined) {
          complete = false;
          break;
        }
        ordered.push(fileName);
      }
      if (complete) {
        out.push({ prefix: group.prefix, total: group.total, width: group.width, complete: true, files: ordered });
        continue;
      }
    }
    out.push({
      prefix: group.prefix,
      total: group.total,
      width: group.width,
      complete: false,
      files: [...group.byIndex.values()],
    });
  }
  return out;
}

async function hasEntryOnDisk(filePath: string): Promise<boolean> {
  try {
    await lstat(filePath);
    return true;
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return false;
    throw error;
  }
}

async function hasNonEmptyRegularFile(filePath: string): Promise<boolean> {
  try {
    const info = await stat(filePath);
    return info.isFile() && info.size > 0;
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return false;
    throw error;
  }
}

/**
 * Verify `<modelDir>/tekken.json` is a regular, non-empty, valid JSON object
 * file. Cached by stat stamp so repeated discovery scans do not re-parse a
 * ~33 MiB vocabulary on every poll. Real I/O errors (e.g. `EACCES`) propagate
 * to `onEntryFailure`.
 */
async function hasValidTekkenJson(modelDir: string): Promise<boolean> {
  const tekkenPath = join(modelDir, 'tekken.json');
  let info;
  try {
    info = await stat(tekkenPath, { bigint: true });
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return false;
    throw error;
  }
  if (!info.isFile() || info.size <= 0n || info.size > BigInt(MAX_TEKKEN_JSON_BYTES)) return false;
  const stamp = `${info.dev}:${info.ino}:${info.size}:${info.mtimeNs}:${info.ctimeNs}`;
  const cached = tekkenValidationCache.get(tekkenPath);
  if (cached?.stamp === stamp) return cached.valid;

  const raw = await readBoundedRegularFile(tekkenPath, MAX_TEKKEN_JSON_BYTES);
  let valid = false;
  if (raw !== null) {
    try {
      const parsed: unknown = JSON.parse(raw.toString('utf8'));
      valid = typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed);
    } catch {
      valid = false;
    }
  }
  if (tekkenValidationCache.size >= TEKKEN_VALIDATION_CACHE_MAX) tekkenValidationCache.clear();
  tekkenValidationCache.set(tekkenPath, { stamp, valid });
  return valid;
}

/**
 * Verify a NemoChonk checkpoint holds a complete safetensors weight set
 * matching native `discover_safetensors_shards` (`models/nemochonk/weights.rs`):
 * - Whenever `consolidated.safetensors.index.json` or `model.safetensors.index.json`
 *   exists, parse `weight_map` and require EVERY referenced shard to exist as a
 *   regular non-empty file (never falling back when an index is present).
 * - Otherwise (unindexed), require no dangling primary safetensors symlink, and
 *   either a regular non-empty single weight file (`consolidated.safetensors`,
 *   `model.safetensors`, `weights.safetensors`) or complete numbered split shard
 *   set(s) `<prefix>-<idx>-of-<total>.safetensors` where every shard `1..=total`
 *   exists as a regular non-empty file.
 */
async function hasCompleteNemoChonkWeights(modelDir: string, inventory: ModelFileInventory): Promise<boolean> {
  for (const indexFileName of ['consolidated.safetensors.index.json', 'model.safetensors.index.json'] as const) {
    const indexPath = join(modelDir, indexFileName);
    if (!(await hasEntryOnDisk(indexPath))) continue;
    const raw = await readBoundedRegularFile(indexPath, MAX_NEMOCHONK_INDEX_BYTES);
    if (raw === null) return false;
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw.toString('utf8')) as unknown;
    } catch {
      return false;
    }
    if (!nonEmptyRecord(parsed) || !nonEmptyRecord(parsed.weight_map)) return false;
    const uniqueShards = new Set<string>();
    for (const value of Object.values(parsed.weight_map)) {
      if (typeof value !== 'string' || !isSafeRelativeShardPath(value)) return false;
      uniqueShards.add(value);
    }
    if (uniqueShards.size === 0) return false;
    for (const shard of uniqueShards) {
      if (!(await hasNonEmptyRegularFile(join(modelDir, shard)))) return false;
    }
    return true;
  }

  if (inventory.hasDeadPrimarySafetensors) return false;
  for (const name of inventory.files) {
    if (isNemoChonkSingleWeightName(name) && (await hasNonEmptyRegularFile(join(modelDir, name)))) {
      return true;
    }
  }
  const shardGroups = collectNemoChonkSplitShardGroups(inventory.files);
  if (shardGroups.length === 0) return false;
  for (const group of shardGroups) {
    if (!group.complete) return false;
    for (const name of group.files) {
      if (!(await hasNonEmptyRegularFile(join(modelDir, name)))) return false;
    }
  }
  return true;
}

async function isCompleteNemoChonkCheckpoint(modelDir: string, inventory: ModelFileInventory): Promise<boolean> {
  if (!(await hasValidTekkenJson(modelDir))) return false;
  return await hasCompleteNemoChonkWeights(modelDir, inventory);
}
const UNSUPPORTED_QWEN4_SAFETENSORS_DTYPES = new Set(['F8_E4M3', 'F8_E5M2']);

function isPleNgramTarget(name: string): boolean {
  return /(?:^|\.)ple_embedding\.ngram_embedding(?:\.|$)/.test(name);
}

/**
 * True when `value` is a ModelOpt NVFP4 quantization config supported by native
 * `Qwen4ExpModel`: either pure `NVFP4`, or `MIXED_PRECISION` where every
 * quantized layer is `NVFP4` (e.g. `mlp.experts`) or `FP8` strictly on PLE
 * n-gram embeddings (`ple_embedding.ngram_embedding`).
 */
function isModelOptNvfp4QuantizationConfig(value: unknown): boolean {
  if (!nonEmptyRecord(value)) return false;
  const method = typeof value.quant_method === 'string' ? value.quant_method.toLowerCase() : undefined;
  if (method !== 'modelopt') return false;
  const algo = typeof value.quant_algo === 'string' ? value.quant_algo.toLowerCase() : undefined;
  if (algo === 'nvfp4') return true;
  if (algo !== 'mixed_precision') return false;
  if (nonEmptyRecord(value.quantized_layers)) {
    let hasNvfp4 = false;
    for (const [layerName, layerCfg] of Object.entries(value.quantized_layers)) {
      if (!nonEmptyRecord(layerCfg)) return false;
      const layerAlgo = typeof layerCfg.quant_algo === 'string' ? layerCfg.quant_algo.toLowerCase() : undefined;
      if (layerAlgo === 'nvfp4') {
        hasNvfp4 = true;
      } else if (layerAlgo !== undefined && layerAlgo.includes('fp8')) {
        if (!isPleNgramTarget(layerName)) return false;
      } else {
        return false;
      }
    }
    return hasNvfp4;
  }
  if (nonEmptyRecord(value.config_groups)) {
    let hasNvfp4 = false;
    for (const group of Object.values(value.config_groups)) {
      if (!nonEmptyRecord(group)) return false;
      const weights = group.weights;
      if (!nonEmptyRecord(weights)) return false;
      if (weights.type === 'float' && weights.num_bits === 4) {
        hasNvfp4 = true;
      } else if (weights.type === 'float' && weights.num_bits === 8) {
        const targets = Array.isArray(group.targets) ? group.targets : [];
        if (targets.length === 0 || targets.some((t) => typeof t !== 'string' || !isPleNgramTarget(t))) {
          return false;
        }
      } else {
        return false;
      }
    }
    return hasNvfp4;
  }
  return false;
}

function isModelOptNvfp4Qwen4Config(config: unknown): boolean {
  if (!nonEmptyRecord(config)) return false;
  if (isModelOptNvfp4QuantizationConfig(config.quantization_config)) return true;
  const textConfig = config.text_config;
  return nonEmptyRecord(textConfig) && isModelOptNvfp4QuantizationConfig(textConfig.quantization_config);
}

function isFp8QuantizationConfig(value: unknown): boolean {
  if (!nonEmptyRecord(value)) return false;
  const method = typeof value.quant_method === 'string' ? value.quant_method.toLowerCase() : undefined;
  if (method === 'fp8' || method === 'float8' || method === 'f8_e4m3' || method === 'f8_e5m2') return true;
  if (method === 'compressed-tensors') {
    if (typeof value.format === 'string' && value.format.toLowerCase() === 'float-quantized') return true;
    if (nonEmptyRecord(value.config_groups)) {
      for (const group of Object.values(value.config_groups)) {
        if (!nonEmptyRecord(group)) continue;
        const weights = group.weights;
        if (nonEmptyRecord(weights) && weights.type === 'float' && weights.num_bits === 8) return true;
      }
    }
  }
  if (method === 'modelopt') {
    const algo = typeof value.quant_algo === 'string' ? value.quant_algo.toLowerCase() : undefined;
    if (algo !== undefined && algo.includes('fp8')) return true;
    if (algo === 'mixed_precision') {
      if (nonEmptyRecord(value.quantized_layers)) {
        for (const [layerName, layerCfg] of Object.entries(value.quantized_layers)) {
          if (!nonEmptyRecord(layerCfg)) continue;
          const layerAlgo = typeof layerCfg.quant_algo === 'string' ? layerCfg.quant_algo.toLowerCase() : undefined;
          if (layerAlgo !== undefined && layerAlgo.includes('fp8') && !isPleNgramTarget(layerName)) {
            return true;
          }
        }
      } else if (nonEmptyRecord(value.config_groups)) {
        for (const group of Object.values(value.config_groups)) {
          if (!nonEmptyRecord(group)) continue;
          const weights = group.weights;
          if (nonEmptyRecord(weights) && weights.type === 'float' && weights.num_bits === 8) {
            const targets = Array.isArray(group.targets) ? group.targets : [];
            if (targets.length === 0 || targets.some((t) => typeof t !== 'string' || !isPleNgramTarget(t))) {
              return true;
            }
          }
        }
      }
    }
  }
  return false;
}

function isUnsupportedQwen4SafetensorsConfig(config: unknown): boolean {
  if (!nonEmptyRecord(config)) return false;
  if (isFp8QuantizationConfig(config.quantization_config)) return true;
  const textConfig = config.text_config;
  return nonEmptyRecord(textConfig) && isFp8QuantizationConfig(textConfig.quantization_config);
}

function errorCode(error: unknown): string | undefined {
  let current: unknown = error;
  while (current instanceof Error) {
    const code = (current as NodeJS.ErrnoException).code;
    if (code !== undefined) return code;
    current = current.cause;
  }
  return undefined;
}

function isMissingOrNonFileFsError(error: unknown): boolean {
  const code = errorCode(error);
  return code === 'ENOENT' || code === 'ENOTDIR' || code === 'EISDIR';
}

const QWEN4_NVFP4_EXPERT_KEY_RE =
  /^(?:model\.language_model\.|language_model\.model\.|language_model\.|model\.)?layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.(weight|weight_scale)$/;

const QWEN4_CANONICAL_PREFIXES = [
  'model.language_model.',
  'language_model.model.',
  'language_model.',
  'model.',
] as const;

const AFFINE_SCALES_DTYPES = new Set(['BF16', 'F16', 'F32']);

function stripQwen4Prefix(key: string): string {
  for (const prefix of QWEN4_CANONICAL_PREFIXES) {
    if (key.startsWith(prefix)) return key.slice(prefix.length);
  }
  return key;
}

function isMlxAffineQuantizationBlock(value: unknown): boolean {
  if (!nonEmptyRecord(value)) return false;
  if (typeof value.bits !== 'number' || !Number.isFinite(value.bits)) return false;
  const mode = typeof value.mode === 'string' && value.mode !== '' ? value.mode.toLowerCase() : 'affine';
  return mode === 'affine';
}

function isMlxAffineQwen4Config(config: unknown): boolean {
  if (!nonEmptyRecord(config)) return false;
  if (isMlxAffineQuantizationBlock(config.quantization)) return true;
  if (isMlxAffineQuantizationBlock(config.quantization_config)) return true;
  const textConfig = config.text_config;
  if (nonEmptyRecord(textConfig)) {
    if (isMlxAffineQuantizationBlock(textConfig.quantization)) return true;
    if (isMlxAffineQuantizationBlock(textConfig.quantization_config)) return true;
  }
  return false;
}

/**
 * In a ModelOpt NVFP4 `qwen4_exp` checkpoint, `F8_E4M3` is supported for:
 * - FP8 PLE n-gram embedding tables (`*.ple_embedding.ngram_embedding.*`)
 * - Per-expert NVFP4 block scale tensors (`layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight_scale`)
 * Dense FP8 linear weights and dense NVFP4 `U8` projections remain unsupported
 * (matching native `qwen4_exp/weights/mod.rs::index_safe`).
 */
function isSupportedModelOptQwen4Fp8Tensor(key: string, header: Record<string, unknown>): boolean {
  if (isPleNgramTarget(key)) return true;
  const match = QWEN4_NVFP4_EXPERT_KEY_RE.exec(key);
  if (match?.[1] === 'weight_scale') {
    const weightKey = key.slice(0, -'_scale'.length);
    const weightEntry = header[weightKey];
    if (nonEmptyRecord(weightEntry) && weightEntry.dtype !== 'U8') return false;
    return true;
  }
  return false;
}

function isSupportedModelOptQwen4U8Tensor(key: string): boolean {
  const match = QWEN4_NVFP4_EXPERT_KEY_RE.exec(key);
  return match?.[1] === 'weight' || match?.[1] === 'weight_scale';
}

function parsePositive2DShape(value: unknown): [number, number] | null {
  if (!Array.isArray(value) || value.length !== 2) return null;
  const [rows, cols] = value;
  if (
    typeof rows !== 'number' ||
    typeof cols !== 'number' ||
    !Number.isSafeInteger(rows) ||
    !Number.isSafeInteger(cols) ||
    rows <= 0 ||
    cols <= 0
  ) {
    return null;
  }
  return [rows, cols];
}

function parseTensorByteLength(entry: Record<string, unknown>, dataBase: number, fileSize: number): number | null {
  const offsets = entry.data_offsets;
  if (!Array.isArray(offsets) || offsets.length !== 2) return null;
  const [start, end] = offsets;
  if (
    typeof start !== 'number' ||
    typeof end !== 'number' ||
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(end) ||
    start < 0 ||
    end < start ||
    dataBase + end > fileSize
  ) {
    return null;
  }
  return end - start;
}

interface ParsedSafetensorsHeader {
  header: Record<string, unknown>;
  dataBase: number;
  fileSize: number;
}

/**
 * Read and parse the JSON header of a single safetensors shard.
 * Non-safetensors stubs (where the 8-byte header length exceeds file bounds or
 * JSON fails to parse) return `null` so metadata-only fixtures remain discoverable.
 * Real I/O errors (`EACCES`, `EPERM`, `EIO`, etc.) propagate to discovery's
 * `onEntryFailure` handler.
 */
async function readSafetensorsHeader(filePath: string): Promise<ParsedSafetensorsHeader | null> {
  let handle: Awaited<ReturnType<typeof open>> | undefined;
  try {
    handle = await open(filePath, constants.O_RDONLY | constants.O_NONBLOCK);
    const info = await handle.stat();
    if (!info.isFile() || info.size < 8) return null;
    const lenBuf = Buffer.allocUnsafe(8);
    const { bytesRead } = await handle.read(lenBuf, 0, 8, 0);
    if (bytesRead < 8) return null;
    const rawLen = lenBuf.readBigUInt64LE(0);
    if (rawLen === 0n || rawLen > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) return null;
    const headerLen = Number(rawLen);
    if (8 + headerLen > info.size) return null;
    const hdrBuf = Buffer.allocUnsafe(headerLen);
    let filled = 0;
    while (filled < headerLen) {
      const read = await handle.read(hdrBuf, filled, headerLen - filled, 8 + filled);
      if (read.bytesRead <= 0) return null;
      filled += read.bytesRead;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(hdrBuf.toString('utf8')) as unknown;
    } catch {
      return null;
    }
    if (!nonEmptyRecord(parsed)) return null;
    return { header: parsed, dataBase: 8 + headerLen, fileSize: info.size };
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return null;
    throw error;
  } finally {
    if (handle !== undefined) {
      await handle.close().catch(() => undefined);
    }
  }
}

function isPathWithinRoot(canonicalRoot: string, canonicalTarget: string): boolean {
  const rel = relative(canonicalRoot, canonicalTarget);
  return rel !== '' && rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel);
}

function isSameOrAncestorPath(dir: string, target: string): boolean {
  const rel = relative(dir, target);
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel));
}

async function readBoundedRegularFile(filePath: string, maxBytes: number): Promise<Buffer | null> {
  let handle: Awaited<ReturnType<typeof open>> | undefined;
  try {
    handle = await open(filePath, constants.O_RDONLY | constants.O_NONBLOCK);
    const info = await handle.stat();
    if (!info.isFile() || info.size <= 0 || info.size > maxBytes) return null;
    const buf = Buffer.allocUnsafe(info.size);
    let filled = 0;
    while (filled < info.size) {
      const read = await handle.read(buf, filled, info.size - filled, filled);
      if (read.bytesRead <= 0) return null;
      filled += read.bytesRead;
    }
    return buf;
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return null;
    throw error;
  } finally {
    if (handle !== undefined) {
      await handle.close().catch(() => undefined);
    }
  }
}

async function resolveShardWithinRoot(canonicalRoot: string, shardPath: string): Promise<string | null> {
  try {
    const canonicalShard = await realpath(shardPath);
    if (!isPathWithinRoot(canonicalRoot, canonicalShard)) return null;
    const info = await stat(canonicalShard);
    return info.isFile() ? canonicalShard : null;
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return null;
    throw error;
  }
}

/**
 * Parse `model.safetensors.index.json` matching native `Qwen4Exp` (`weights/mod.rs::index_safe`):
 * deduplicate `weight_map` shard filenames, reject malformed entries, missing shards, or any
 * path/symlink escaping `modelDir`, and return the canonical shard paths.
 */
async function resolveIndexedSafetensorsShards(
  modelDir: string,
  indexFileName = 'model.safetensors.index.json',
): Promise<string[] | null> {
  let canonicalRoot: string;
  try {
    canonicalRoot = await realpath(modelDir);
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return null;
    throw error;
  }
  const raw = await readBoundedRegularFile(join(modelDir, indexFileName), MAX_SAFETENSORS_HEADER_BYTES);
  if (raw === null) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw.toString('utf8')) as unknown;
  } catch {
    return null;
  }
  if (!nonEmptyRecord(parsed) || !nonEmptyRecord(parsed.weight_map)) return null;
  const uniqueNames = new Set<string>();
  for (const value of Object.values(parsed.weight_map)) {
    if (typeof value !== 'string' || value.length === 0) return null;
    uniqueNames.add(value);
  }
  const shards: string[] = [];
  for (const name of [...uniqueNames].sort()) {
    const resolved = await resolveShardWithinRoot(canonicalRoot, resolve(modelDir, name));
    if (resolved === null) return null;
    shards.push(resolved);
  }
  return shards.length > 0 ? shards : null;
}

/**
 * Resolve the exact safetensors shard set native `Qwen4Exp` (`weights/mod.rs::index_safe`)
 * opens for `modelDir`: when `model.safetensors.index.json` exists, use strictly its
 * `weight_map` shards (never falling back to an unused `model.safetensors`); otherwise
 * inspect single-file `model.safetensors`. Returns `null` when no loadable shard set exists.
 */
async function resolveQwen4SafetensorsShards(modelDir: string): Promise<string[] | null> {
  const indexPath = join(modelDir, 'model.safetensors.index.json');
  let indexExists = false;
  try {
    await stat(indexPath);
    indexExists = true;
  } catch (error) {
    if (!isMissingOrNonFileFsError(error)) throw error;
  }
  if (indexExists) {
    return resolveIndexedSafetensorsShards(modelDir);
  }
  let canonicalRoot: string;
  try {
    canonicalRoot = await realpath(modelDir);
  } catch (error) {
    if (isMissingOrNonFileFsError(error)) return null;
    throw error;
  }
  const single = await resolveShardWithinRoot(canonicalRoot, join(modelDir, 'model.safetensors'));
  return single === null ? null : [single];
}

/**
 * Validate all resolved safetensors shard headers against native `Qwen4ExpModel`'s
 * safetensors store (`weights/mod.rs::index_safe` and `attach_mxfp8_scales`):
 * - Reject unsupported FP8 (`F8_E4M3` / `F8_E5M2`) tensors except ModelOpt NVFP4
 *   expert `weight_scale` and PLE n-gram tables when `allowModelOptNvfp4` is true.
 * - Reject unsupported `U8` tensors except ModelOpt NVFP4 expert weights/scales and
 *   valid MXFP8 `[N, K/32]` `.scales` tensors.
 * - Across the entire shard set, require 1-to-1 MXFP8 pairing between every `U8`
 *   `.scales` `[N, K/32]` and a matching `U32` `.weight` `[N, K/4]` (`K % 32 === 0`,
 *   matching byte lengths, no duplicates), while still accepting traditional MLX
 *   affine quantized checkpoints (`U32` `.weight` paired with `BF16`/`F16`/`F32`
 *   `.scales`, or configs explicitly declaring MLX affine quantization).
 */
async function hasUnsupportedQwen4SafetensorsWeights(
  shardPaths: readonly string[],
  allowModelOptNvfp4 = false,
  allowMlxAffine = false,
): Promise<boolean> {
  const u32Weights = new Map<string, { shape: [number, number] | null; byteLen: number | null }>();
  const mxfp8Scales = new Map<string, { shape: [number, number]; byteLen: number }>();
  const affineScaleWeightKeys = new Set<string>();
  const nonU32WeightKeys = new Set<string>();

  for (const filePath of shardPaths) {
    const shard = await readSafetensorsHeader(filePath);
    if (shard === null) continue;
    const { header, dataBase, fileSize } = shard;
    for (const [key, entry] of Object.entries(header)) {
      if (key === '__metadata__' || !nonEmptyRecord(entry)) continue;
      const dtype = typeof entry.dtype === 'string' ? entry.dtype : undefined;
      if (dtype === undefined) continue;

      if (UNSUPPORTED_QWEN4_SAFETENSORS_DTYPES.has(dtype)) {
        if (allowModelOptNvfp4 && dtype === 'F8_E4M3' && isSupportedModelOptQwen4Fp8Tensor(key, header)) {
          continue;
        }
        return true;
      }

      const canonicalKey = stripQwen4Prefix(key);

      if (dtype === 'U8') {
        if (allowModelOptNvfp4 && isSupportedModelOptQwen4U8Tensor(key)) {
          continue;
        }
        if (!canonicalKey.endsWith('.scales')) {
          return true;
        }
        const shape = parsePositive2DShape(entry.shape);
        const byteLen = parseTensorByteLength(entry, dataBase, fileSize);
        if (shape === null || byteLen === null) {
          return true;
        }
        const expectedBytes = shape[0] * shape[1];
        if (!Number.isSafeInteger(expectedBytes) || byteLen !== expectedBytes) {
          return true;
        }
        const weightKey = `${canonicalKey.slice(0, -'.scales'.length)}.weight`;
        if (mxfp8Scales.has(weightKey) || affineScaleWeightKeys.has(weightKey)) {
          return true;
        }
        mxfp8Scales.set(weightKey, { shape, byteLen });
        continue;
      }

      if (dtype === 'U32') {
        if (!canonicalKey.endsWith('.weight')) {
          return true;
        }
        if (u32Weights.has(canonicalKey) || nonU32WeightKeys.has(canonicalKey)) {
          return true;
        }
        u32Weights.set(canonicalKey, {
          shape: parsePositive2DShape(entry.shape),
          byteLen: parseTensorByteLength(entry, dataBase, fileSize),
        });
        continue;
      }

      if (canonicalKey.endsWith('.weight')) {
        if (u32Weights.has(canonicalKey)) {
          return true;
        }
        nonU32WeightKeys.add(canonicalKey);
      } else if (canonicalKey.endsWith('.scales') && AFFINE_SCALES_DTYPES.has(dtype)) {
        const weightKey = `${canonicalKey.slice(0, -'.scales'.length)}.weight`;
        if (mxfp8Scales.has(weightKey)) {
          return true;
        }
        affineScaleWeightKeys.add(weightKey);
      }
    }
  }

  for (const [weightKey, scales] of mxfp8Scales) {
    const weight = u32Weights.get(weightKey);
    if (weight === undefined || weight.shape === null || weight.byteLen === null) {
      return true;
    }
    const [n, kU32] = weight.shape;
    if (kU32 % 8 !== 0) {
      return true;
    }
    const k = kU32 * 4;
    const expectedWeightBytes = n * k;
    if (
      !Number.isSafeInteger(k) ||
      !Number.isSafeInteger(expectedWeightBytes) ||
      weight.byteLen !== expectedWeightBytes
    ) {
      return true;
    }
    const expectedScaleCols = k / 32;
    if (scales.shape[0] !== n || scales.shape[1] !== expectedScaleCols) {
      return true;
    }
    const expectedScaleBytes = n * expectedScaleCols;
    if (!Number.isSafeInteger(expectedScaleBytes) || scales.byteLen !== expectedScaleBytes) {
      return true;
    }
  }

  for (const weightKey of u32Weights.keys()) {
    if (mxfp8Scales.has(weightKey)) continue;
    if (affineScaleWeightKeys.has(weightKey)) continue;
    if (allowMlxAffine) continue;
    return true;
  }

  return false;
}

/**
 * Validate whether a `qwen4_exp` directory holds a loadable safetensors checkpoint
 * (BF16, MLX-quantized, or ModelOpt NVFP4 + optional FP8 PLE n-gram embeddings).
 * Returns the canonical shard paths when loadable, or `null` when weights are absent, broken,
 * escaping `modelDir`, or unsupported dense FP8. Real I/O errors propagate to `onEntryFailure`.
 */
async function resolveSupportedQwen4SafetensorsShards(modelDir: string, config: unknown): Promise<string[] | null> {
  if (isUnsupportedQwen4SafetensorsConfig(config)) return null;
  const shards = await resolveQwen4SafetensorsShards(modelDir);
  if (shards === null) return null;
  const allowModelOptNvfp4 = isModelOptNvfp4Qwen4Config(config);
  const allowMlxAffine = isMlxAffineQwen4Config(config);
  if (await hasUnsupportedQwen4SafetensorsWeights(shards, allowModelOptNvfp4, allowMlxAffine)) return null;
  return shards;
}

/**
 * Whether `dir`'s primary safetensors should suppress GGUF discovery inside `dir`.
 * An unsupported or incomplete `qwen4_exp` safetensors checkpoint (e.g. FP8 index/shards)
 * — or a config-less directory whose resolved safetensors index/file carries FP8 tensors —
 * must not hide working GGUFs.
 */
async function hasSuppressingSafetensors(dir: string, inventory: ModelFileInventory): Promise<boolean> {
  if (!inventory.hasPrimarySafetensors) return false;
  let modelType: ModelType;
  try {
    modelType = await detectModelType(dir);
  } catch (err) {
    if (errorCode(err) === 'ENOENT') {
      const shards = await resolveQwen4SafetensorsShards(dir);
      if (shards !== null && (await hasUnsupportedQwen4SafetensorsWeights(shards))) {
        return false;
      }
      return true;
    }
    if (isEvaluationFailure(err)) throw err;
    return true;
  }
  if (modelType !== 'qwen4_exp' && modelType !== 'clef') return true;
  const config = await readModelConfig(dir);
  if (modelType === 'clef' && matchFamily(dir, config) !== 'qwen4_exp') return true;
  return (await resolveSupportedQwen4SafetensorsShards(dir, config)) !== null;
}

/**
 * Read cheap discovery metadata from `<modelPath>/config.json`.
 *
 * The trained context window comes from:
 * root `max_position_embeddings` first (qwen3, lfm2), then
 * `text_config.max_position_embeddings` (qwen3_5, qwen3_5_moe, gemma4
 * unified), else the family fallback.
 *
 * Image support is advertised only when a family with a native multimodal
 * implementation carries its valid, non-empty vision marker: `vision_config`
 * for Qwen, and either `vision_config` or `unified_vision_config` for Gemma.
 * This lets the agent's model picker and `--list-models` expose checkpoint capability
 * without loading weights. The first resident load remains authoritative and
 * reconciles this optimistic config-level advertisement via
 * `session.supportsImages()` (for example, when conversion stripped an
 * incompatible vision tower).
 *
 * `detectModelType` already parsed this file, so a read/parse failure here
 * (e.g. a racing rewrite) lands on the context fallback and text-only input
 * instead of dropping the model or guessing a positive capability.
 */
async function hasSiblingMmprojGguf(dir: string): Promise<boolean> {
  try {
    const entries = await readdir(dir, { withFileTypes: true });
    for (const entry of entries) {
      const lower = entry.name.toLowerCase();
      if (!lower.startsWith('mmproj-') || !lower.endsWith('.gguf')) continue;
      if ((await resolveDirentKind(dir, entry)) === 'file') return true;
    }
    return false;
  } catch {
    return false;
  }
}

/**
 * Whether an Inkling2 GGUF load of `weightPath` pairs a vision projector from `dir`, by the loader's rule
 * (`inkling2_native_mmproj`): only a readable `mmproj-*.gguf` whose header states `clip.vision.projector_type`
 * `inkling2v` counts, and two at the best precision with no `mmproj-<weight file name>` leave the load text-only.
 */
async function inkling2PairsProjector(dir: string, weightPath: string): Promise<boolean> {
  try {
    const weightName = basename(await realpath(weightPath));
    const projectors: string[] = [];
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      if (!isGgufProjectorName(entry.name) || (await resolveDirentKind(dir, entry)) !== 'file') continue;
      try {
        const metadata = await readGgufDiscoveryMetadata(join(dir, entry.name));
        if (metadata.architecture === 'clip' && metadata.projectorType === 'inkling2v') projectors.push(entry.name);
      } catch {
        continue;
      }
    }
    return pickGgufProjector('inkling2', weightName, projectors)?.name !== undefined;
  } catch {
    return false;
  }
}

async function matchingClipProjectors(
  dir: string,
  expectedProjectorType: string,
  embeddingLength: number | undefined,
): Promise<string[]> {
  const projectors: string[] = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (!isGgufProjectorName(entry.name) || (await resolveDirentKind(dir, entry)) !== 'file') continue;
    try {
      const metadata = await readGgufDiscoveryMetadata(join(dir, entry.name));
      if (
        metadata.architecture === 'clip' &&
        metadata.hasVisionEncoder === true &&
        metadata.clipProjectorType === expectedProjectorType &&
        metadata.projectionDim !== undefined &&
        (embeddingLength === undefined || metadata.projectionDim === embeddingLength)
      ) {
        projectors.push(entry.name);
      }
    } catch {
      continue;
    }
  }
  return projectors;
}

/**
 * Whether a GGUF load of `weightPath` for `architecture` (`qwen4exp` or `hy_v4_flash`) pairs a CLIP vision projector
 * from `searchDirs` (checked in sibling-before-parent, logical-before-canonical order, deduplicated by canonical path
 * to mirror Rust's `attach_mmproj` / `discover_hy4_mmproj`): only a readable `mmproj-*.gguf` with
 * `general.architecture === "clip"`, `clip.has_vision_encoder === true`, `clip.projector_type === expectedProjectorType`,
 * and matching `clip.vision.projection_dim` counts, and same-tier ties fail closed.
 */
async function clipPairsProjector(
  architecture: string,
  expectedProjectorType: string,
  searchDirs: readonly string[],
  weightPath: string,
  embeddingLength: number | undefined,
): Promise<boolean> {
  try {
    const weightName = basename(await realpath(weightPath));
    const seen = new Set<string>();
    for (const candidateDir of searchDirs) {
      let canonicalDir: string;
      try {
        canonicalDir = await realpath(candidateDir);
      } catch {
        continue;
      }
      if (seen.has(canonicalDir)) continue;
      seen.add(canonicalDir);
      let matched: string[];
      try {
        matched = await matchingClipProjectors(canonicalDir, expectedProjectorType, embeddingLength);
      } catch {
        continue;
      }
      if (matched.length === 0) continue;
      const choice = pickGgufProjector(architecture, weightName, matched);
      if (choice === undefined) return false;
      if (choice.name !== undefined) return true;
      if (choice.tied.length > 0) return false;
    }
    return false;
  } catch {
    return false;
  }
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function finiteInt32(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value >= -2_147_483_648 && value <= 2_147_483_647
    ? value
    : undefined;
}

/** Maximum size of `generation_config.json` read during lightweight discovery. */
const MAX_GENERATION_CONFIG_BYTES = 256 * 1024;

/**
 * Read per-checkpoint sampling overrides from `<modelDir>/generation_config.json`
 * when `do_sample === true`. Checkpoints that ship placeholder configs with
 * `do_sample: false` (e.g. Muse-Glimmer) or omit `do_sample` return `undefined`
 * so the family launch preset remains untouched.
 *
 * Uses {@link readBoundedRegularFile} (`O_NONBLOCK` + regular-file + byte cap)
 * so a FIFO, symlinked pipe, or oversized file can never stall discovery.
 */
async function readGenerationConfigSamplingOverlay(modelDir: string): Promise<ChatConfig | undefined> {
  let raw: Buffer | null;
  try {
    raw = await readBoundedRegularFile(join(modelDir, 'generation_config.json'), MAX_GENERATION_CONFIG_BYTES);
  } catch {
    return undefined;
  }
  if (raw === null) return undefined;
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw.toString('utf8'));
  } catch {
    return undefined;
  }
  if (!nonEmptyRecord(parsed) || parsed.do_sample !== true) {
    return undefined;
  }
  const overlay: ChatConfig = {};
  let hasAny = false;
  const temperature = finiteNumber(parsed.temperature);
  if (temperature !== undefined && temperature >= 0) {
    overlay.temperature = temperature;
    hasAny = true;
  }
  const topP = finiteNumber(parsed.top_p);
  if (topP !== undefined && topP >= 0) {
    overlay.topP = topP;
    hasAny = true;
  }
  const topK = finiteInt32(parsed.top_k);
  if (topK !== undefined && topK >= 0) {
    overlay.topK = topK;
    hasAny = true;
  }
  const minP = finiteNumber(parsed.min_p);
  if (minP !== undefined && minP >= 0) {
    overlay.minP = minP;
    hasAny = true;
  }
  const repetitionPenalty = finiteNumber(parsed.repetition_penalty);
  if (repetitionPenalty !== undefined && repetitionPenalty > 0) {
    overlay.repetitionPenalty = repetitionPenalty;
    hasAny = true;
  }
  const presencePenalty = finiteNumber(parsed.presence_penalty);
  if (presencePenalty !== undefined) {
    overlay.presencePenalty = presencePenalty;
    hasAny = true;
  }
  return hasAny ? overlay : undefined;
}

async function readDiscoveryMetadata(
  modelPath: string,
  modelType: ModelType,
  fallbackContextWindow: number,
): Promise<DiscoveryMetadata> {
  try {
    const config = (await readModelConfig(modelPath)) as Record<string, unknown>;
    const root =
      positiveInteger(config.max_position_embeddings) ??
      positiveInteger(config.max_seq_len) ??
      positiveInteger(config.model_max_length);
    const textConfig = config.text_config;
    const nested = nonEmptyRecord(textConfig)
      ? (positiveInteger(textConfig.max_position_embeddings) ??
        positiveInteger(textConfig.max_seq_len) ??
        positiveInteger(textConfig.model_max_length))
      : undefined;
    const supportsImages =
      familyDataFor(modelType)?.visionConfigKeys?.some((key) => nonEmptyRecord(config[key])) ?? false;
    const draftOnly = isDraftOnlyConfig(config);

    return {
      contextWindow: root ?? nested ?? fallbackContextWindow,
      supportsImages,
      draftOnly,
      config,
    };
  } catch {
    return { contextWindow: fallbackContextWindow, supportsImages: false, draftOnly: false, config: undefined };
  }
}

/**
 * Walk the cause chain for an errno. An "absent" code (ENOENT/ENOTDIR) is a
 * definitive answer — the config or asset does not exist — not a failure, and
 * a code-free error (bad GGUF header, corrupt JSON, unsupported family) is a
 * definitive "not this model". Only a real I/O errno means the entry could
 * not be evaluated at all and MIGHT be a model missing from the result.
 */
function isEvaluationFailure(error: unknown): boolean {
  let current: unknown = error;
  while (current instanceof Error) {
    const code = (current as NodeJS.ErrnoException).code;
    if (code !== undefined) return code !== 'ENOENT' && code !== 'ENOTDIR';
    current = current.cause;
  }
  return false;
}

/** Options for {@link discoverLocalChatModels}. */
export interface DiscoveryScanOptions {
  /** Server-only opt-in: decision models must stay out of chat clients. */
  includeDecisions?: boolean;
  /**
   * Called when a directory entry or GGUF file could not be evaluated and may
   * have been omitted from the result — the scan was INCOMPLETE. Per-entry
   * failures are still swallowed so one corrupt model never kills discovery
   * for the server host, agent provider, and dashboard that share this code;
   * the callback only exposes that the result is not evidence of emptiness.
   * Lets callers separate "scan completed, zero models" from "couldn't look" —
   * a permanent versus retryable empty result.
   */
  onEntryFailure?: (error: unknown, entryPath: string) => void;
}

/**
 * Scan `modelsDir` for chat-capable model subdirectories, Gemma4/Muse/Qwen4 GGUFs, and
 * dense Qwen3.5/Qwen3.8 `Q<number>_K_XL.gguf` / `Q<number>_K_M.gguf` / `UD-IQ*.gguf` files. GGUF files may live directly
 * under `modelsDir`, one level inside a downloaded GGUF repository, or in one of its
 * variant folders (`<repo>/UD-Q4_K_XL/*.gguf`) when the repository root holds no
 * target GGUF and no primary safetensors. Each is
 * registered by filename stem so quant variants remain independently selectable.
 *
 * A MISSING dir yields `[]` — nothing is installed. A dir that exists but
 * cannot be read THROWS: "scan failed" is not "confirmed empty", and callers
 * decide those differently (the desktop supervisor treats confirmed-empty as
 * permanent and stops retrying; an I/O error may clear on the next attempt).
 * Entries with an undetectable config, a non-generative type, or no launch
 * preset are skipped silently (warnings only when `MLX_DEBUG` is set) — but an
 * entry the scan could not even evaluate is reported through
 * `opts.onEntryFailure`, so an empty result carries evidence of whether it
 * means "nothing installed" or "couldn't check". No weights are loaded.
 * Results are sorted by name.
 */
export async function discoverLocalChatModels(
  modelsDir: string,
  opts?: DiscoveryScanOptions,
): Promise<LocalChatModel[]> {
  const debug = Boolean(process.env.MLX_DEBUG);
  const reportFailure = (error: unknown, entryPath: string): void => {
    if (isEvaluationFailure(error)) opts?.onEntryFailure?.(error, entryPath);
  };

  let entries: Dirent[];
  try {
    entries = await readdir(modelsDir, { withFileTypes: true });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
    throw error;
  }
  const modelsDirReal = await realpath(modelsDir).catch(() => modelsDir);
  // Collision resolution below gives the first occurrence the bare filename
  // stem. Directory enumeration order is unspecified, so sort before assigning
  // IDs to keep persisted `mlx/<id>` selections stable across filesystems.
  entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

  /** A listed model before its id: ids are given after the scan, in scan order. */
  interface Found {
    model: Omit<LocalChatModel, 'name' | 'base' | 'variant'>;
    preferredName: string;
    scopeName: string;
    /** A split set's file name without `.gguf`: its id when every GGUF was named by its file. */
    splitFileId: string | undefined;
    naming: (id: string) => ModelVariantName;
  }
  const found: Found[] = [];

  const append = async (
    preferredName: string,
    path: string,
    metadataRoot: string,
    modelType: ModelType,
    scopeName: string,
    format: ModelFormat,
    splitFileId: string | undefined,
    naming: (config: unknown, id: string) => ModelVariantName,
    ggufMetadata?: Pick<
      GgufDiscoveryMetadata,
      'chatTemplate' | 'hasEmbeddedGpt2Tokenizer' | 'embeddingLength' | 'contextLength' | 'hasInlineVision' | 'sampling'
    >,
    ggufProjectorDirs?: readonly string[],
  ): Promise<void> => {
    const decision = familyDataFor(modelType)?.kind === 'decision' && opts?.includeDecisions === true;
    if (NON_GENERATIVE_FAMILY_IDS.has(modelType) && !decision) return;

    // Fail-closed guards: dead-by-construction for chat families (the
    // family-data row type requires traits + a preset), live for any foreign
    // string that slips through detection.
    const decisionContextCap = modelType === 'clairic' ? 65536 : 16384;
    const basePreset = decision ? { sampling: {}, maxOutputTokens: 0 } : launchPresetFor(modelType);
    if (!basePreset) {
      if (debug) console.warn(`[mlx] skip ${path}: no launch preset for ${modelType}`);
      return;
    }
    const baseTraits = decision
      ? { reasoning: false, thinkingLevels: {}, fallbackContextWindow: decisionContextCap }
      : familyTraitsFor(modelType);
    if (!baseTraits) {
      if (debug) console.warn(`[mlx] skip ${path}: no FAMILY_TRAITS entry for ${modelType}`);
      return;
    }

    // Qwen3.5/3.6 and Qwen3.8 share `qwen3_5` (and potentially `qwen3_5_moe`);
    // Qwen3.8-Flash-Next and Qwen4-35B-A3B share `qwen4_exp`;
    // Muse-Glimmer 1.0 and 1.5 share `muse_glimmer`.
    // For `qwen3_5`/`qwen3_5_moe` GGUFs, mirror native GGUF preparation
    // (`gguf_plan.rs` + `write_embedded_gpt2_tokenizer`): native only
    // materializes the GGUF's embedded `tokenizer.chat_template` when
    // `tokenizer.json` is absent and embedded GPT-2 tokenizer metadata is
    // present.
    // For `qwen4_exp` GGUFs, native `Qwen4ExpModel::load`
    // (`qwen4_exp/gguf.rs::assets_in`) ALWAYS builds its tokenizer and chat
    // template strictly from embedded GGUF metadata and ignores adjacent
    // `tokenizer.json`/`tokenizer_config.json`/`chat_template.jinja` sidecars.
    let chatTemplate: string | undefined;
    let traits = baseTraits;
    if (
      !decision &&
      (modelType === 'qwen3_5' ||
        modelType === 'qwen3_5_moe' ||
        modelType === 'qwen4_exp' ||
        modelType === 'muse_glimmer')
    ) {
      if (modelType === 'qwen4_exp' && format === 'gguf') {
        chatTemplate = ggufMetadata?.hasEmbeddedGpt2Tokenizer === true ? ggufMetadata.chatTemplate : undefined;
      } else if (modelType === 'muse_glimmer' && format === 'gguf') {
        chatTemplate = (await readDirectoryChatTemplate(metadataRoot)) ?? ggufMetadata?.chatTemplate;
      } else {
        const ggufMaterializesTemplate =
          format === 'gguf' &&
          ggufMetadata?.hasEmbeddedGpt2Tokenizer === true &&
          ggufMetadata.chatTemplate !== undefined &&
          !(await hasRegularFile(join(metadataRoot, 'tokenizer.json')));
        chatTemplate = ggufMaterializesTemplate
          ? ggufMetadata.chatTemplate
          : await readDirectoryChatTemplate(metadataRoot);
      }
      const resolvedEfforts = reasoningEffortsFor(modelType, { chatTemplate });
      if (resolvedEfforts !== baseTraits.reasoningEfforts) {
        traits = { ...baseTraits, reasoningEfforts: resolvedEfforts };
      }
    }

    let preset: LaunchPreset = basePreset;
    if (!decision) {
      // Unified sampling default precedence matching native loaders:
      // family preset (or Muse-Glimmer 1.5 template default) < GGUF `general.sampling.*` < `generation_config.json`.
      // Native `qwen4_exp` GGUF builds assets strictly from embedded GGUF metadata and
      // ignores adjacent JSON files, so skip sibling `generation_config.json` for `qwen4_exp` GGUFs.
      const isMuseGlimmer15 = modelType === 'muse_glimmer' && hasMuseGlimmer15ReasoningEffortTemplate(chatTemplate);
      const defaultSampling = isMuseGlimmer15 ? MUSE_GLIMMER_15_SAMPLING_DEFAULTS : basePreset.sampling;
      const ggufSampling = format === 'gguf' ? ggufMetadata?.sampling : undefined;
      const canReadGenerationConfig = format === 'mlx' || (modelType !== 'qwen4_exp' && metadataRoot !== modelsDirReal);
      const generationSampling = canReadGenerationConfig
        ? await readGenerationConfigSamplingOverlay(metadataRoot)
        : undefined;
      if (isMuseGlimmer15 || ggufSampling !== undefined || generationSampling !== undefined) {
        preset = {
          ...basePreset,
          sampling: {
            ...defaultSampling,
            ...ggufSampling,
            ...generationSampling,
          },
        };
      }
    }

    const ggufContextLength = positiveInteger(ggufMetadata?.contextLength);
    const fallbackContextWindow =
      ggufContextLength === undefined
        ? traits.fallbackContextWindow
        : modelType === 'deepseek_v41'
          ? Math.min(ggufContextLength, traits.fallbackContextWindow)
          : ggufContextLength;
    const metadata = await readDiscoveryMetadata(metadataRoot, modelType, fallbackContextWindow);
    if (metadata.draftOnly) {
      if (debug) console.warn(`[mlx] skip ${path}: companion draft checkpoint is not a chat model`);
      return;
    }
    if (format === 'mlx' && modelType === 'qwen4_exp' && isUnsupportedQwen4SafetensorsConfig(metadata.config)) {
      if (debug) console.warn(`[mlx] skip ${path}: unsupported FP8 safetensors weights for qwen4_exp`);
      return;
    }

    // A Qwen3.5, Qwen4Exp, Hy4-flash, Inkling2 or Gemma4 GGUF load takes its vision tower only from a companion mmproj,
    // and a Qwen3.5 MoE GGUF load never takes one (native_gguf_preflight). Qwen3.5, Qwen4Exp, Hy4-flash and Inkling2
    // ignore config.json; Gemma4 looks for the projector only when config.json declares a vision tower
    // (gemma4_native_preflight).
    let supportsImages: boolean;
    if (modelType === 'clef') {
      const clefConfig =
        nonEmptyRecord(metadata.config) && matchFamily(metadataRoot, metadata.config) === 'qwen4_exp'
          ? metadata.config
          : undefined;
      if (clefConfig === undefined) {
        supportsImages = false;
      } else if (format === 'gguf') {
        const hasCompanionProjector = await clipPairsProjector(
          'qwen4exp',
          'qwen3vl_merger',
          ggufProjectorDirs ?? [metadataRoot],
          path,
          ggufMetadata?.embeddingLength,
        );
        supportsImages =
          hasCompanionProjector || (ggufMetadata?.hasInlineVision === true && nonEmptyRecord(clefConfig.vision_config));
      } else {
        supportsImages = nonEmptyRecord(clefConfig.vision_config);
      }
    } else if (format === 'gguf' && modelType === 'qwen3_5_moe') supportsImages = false;
    else if (format === 'gguf' && modelType === 'qwen3_5') supportsImages = await hasSiblingMmprojGguf(metadataRoot);
    else if (format === 'gguf' && modelType === 'qwen4_exp')
      supportsImages = await clipPairsProjector(
        'qwen4exp',
        'qwen3vl_merger',
        ggufProjectorDirs ?? [metadataRoot],
        path,
        ggufMetadata?.embeddingLength,
      );
    else if (format === 'gguf' && modelType === 'hy_v4_flash')
      supportsImages = await clipPairsProjector(
        'hy_v4_flash',
        'hy_v4_flash',
        ggufProjectorDirs ?? [metadataRoot],
        path,
        ggufMetadata?.embeddingLength,
      );
    else if (format === 'gguf' && modelType === 'inkling2')
      supportsImages = await inkling2PairsProjector(metadataRoot, path);
    else if (format === 'gguf' && modelType === 'gemma4')
      supportsImages = metadata.supportsImages && (await hasSiblingMmprojGguf(metadataRoot));
    else
      supportsImages =
        metadata.supportsImages ||
        (format === 'gguf' && modelType === 'clairic' && (await hasSiblingMmprojGguf(metadataRoot)));

    const contextWindow = decision
      ? Math.min(decisionContextCap, metadata.contextWindow)
      : format === 'gguf' && modelType === 'qwen4_exp' && ggufContextLength !== undefined
        ? ggufContextLength
        : metadata.contextWindow;

    // Automatic companions can be installed or removed after this startup
    // scan. The host resolves them on each load; draftModelPath is reserved
    // for caller-supplied paths that the loader must treat as authoritative.
    found.push({
      model: {
        path,
        modelType,
        preset,
        traits,
        contextWindow,
        supportsImages,
        format,
      },
      preferredName,
      scopeName,
      splitFileId,
      naming: (id) => naming(metadata.config, id),
    });
  };

  /** `repoFolder` is undefined for a loose file in the models root; `variantFolder` for a file in the repo folder. */
  const appendGguf = async (
    name: string,
    metadataRoot: string,
    scopeName: string,
    repoFolder: string | undefined,
    variantFolder: string | undefined,
  ): Promise<void> => {
    const path = join(metadataRoot, name);
    try {
      // Never open split shards past part 00001 (no family opens shard 2..N directly).
      const parsedName = parseGgufFileName(name);
      if (parsedName !== undefined && parsedName.shards > 1 && parsedName.ordinal !== 1) return;

      // `resolveDirentKind` admits a symlinked `.gguf`, but native preflight
      // canonicalizes it before preparing the separate small asset dir, so
      // every check that looks BESIDE the file — family detection's sibling
      // config.json, the `requiresAssets` gate, discovery metadata — must run
      // against the resolved target's directory, not the link's. `realpath`
      // also resolves a symlinked PARENT directory, covering a linked-in
      // model dir wholesale. The recorded path stays the lexical link path:
      // loading it reaches the same canonical file either way.
      const canonical = await realpath(path);
      const assetsRoot = dirname(canonical);
      const clef2Options = {
        allowLogicalParent: variantFolder !== undefined,
        boundaryRootReal: modelsDirReal,
        canonicalPath: canonical,
      };
      // Resolve Clef-2 sidecars in logical-before-canonical, sibling-before-parent
      // order (matching Rust `qwen4_exp::clef::sidecar_dir`, bounded by `modelsDirReal`)
      // BEFORE reading the GGUF header so:
      // - Cross-volume Locate bundles (where the managed logical folder holds Clef-2's
      //   `config.json`, `joint_head*`, and tokenizer while the symlinked external
      //   GGUF has no sidecars) are classified as `'clef'`, never `'qwen4_exp'`.
      // - A CLEF-1 (or non-`qwen4exp`) GGUF beside a Clef-2 `config.json` is still
      //   rejected by the GGUF header check below.
      let modelType: ModelType;
      let effectiveAssetsRoot = assetsRoot;
      let isClef2 = false;
      const logicalClef2Dir =
        path !== canonical
          ? await resolveClef2SidecarDir(path, { ...clef2Options, logicalOnly: true, ignoreClairic: true })
          : undefined;
      if (logicalClef2Dir !== undefined) {
        modelType = 'clef';
        effectiveAssetsRoot = logicalClef2Dir;
        isClef2 = true;
      } else {
        modelType = await detectModelType(canonical, undefined, {
          allowLogicalParent: true,
          boundaryRootReal: modelsDirReal,
          canonicalPath: canonical,
        });
        if (modelType === 'qwen4_exp' || modelType === 'clef') {
          const clef2Dir = await resolveClef2SidecarDir(path, clef2Options);
          if (clef2Dir !== undefined) {
            modelType = 'clef';
            effectiveAssetsRoot = clef2Dir;
            isClef2 = true;
          }
        }
      }

      // Clairic GGUFs wrap a Qwen3.5 backbone (`general.architecture = "qwen35"`),
      // and Clef-2 GGUFs wrap a Qwen4 backbone (`general.architecture = "qwen4exp"`).
      // Validate filename and header against the backbone policy, then register
      // under the promoted decision family.
      const ggufPolicyModelType: ModelType = modelType === 'clairic' ? 'qwen3_5' : isClef2 ? 'qwen4_exp' : modelType;
      const family = familyDataFor(ggufPolicyModelType);
      if (!supportedGgufName(name, ggufPolicyModelType)) return;
      if (isClef2 && !(await hasClef2Tokenizer(effectiveAssetsRoot))) return;
      let ggufMetadata = await readGgufDiscoveryMetadata(canonical);
      // A sibling config must agree with the target header, never a projector
      // or a legacy non-dense `qwen3` GGUF that the dense Qwen3 loader rejects.
      if (ggufMetadata.architecture === 'qwen3' && !ggufMetadata.isQwen3NonDense && path !== canonical) {
        ggufMetadata = await readGgufDiscoveryMetadata(path);
      }
      if (ggufHeaderModelType(ggufMetadata) !== ggufPolicyModelType) return;
      if (
        isClef2 &&
        !(await hasCompleteClef2GgufSplitSet({
          path,
          canonical,
          metadataRoot,
          assetsRoot,
          name,
          variantFolder,
          modelsDirReal,
          ggufMetadata,
        }))
      ) {
        if (debug) console.warn(`[mlx] skip ${path}: incomplete Clef-2 split GGUF set`);
        return;
      }
      if (
        family?.ggufDiscovery?.requiresAssets &&
        !(await hasGgufAssets(effectiveAssetsRoot, (error) => reportFailure(error, path)))
      ) {
        if (debug)
          console.warn(`[mlx] skip ${path}: native ${modelType} GGUF requires sibling config.json and tokenizer.json`);
        return;
      }
      const names = ggufNames(name, repoFolder, variantFolder);
      const splitFileId = names.split ? name.slice(0, -'.gguf'.length) : undefined;
      // Mirror Rust's `attach_mmproj` sibling-before-parent (logical before canonical)
      // search order while never scanning `modelsDir` (or its ancestors) for flat GGUFs.
      const projectorDirs: string[] = [metadataRoot, assetsRoot];
      if (variantFolder !== undefined) {
        const logicalParent = dirname(metadataRoot);
        if (logicalParent !== metadataRoot) {
          const logicalParentReal = await realpath(logicalParent).catch(() => undefined);
          if (logicalParentReal !== undefined && !isSameOrAncestorPath(logicalParentReal, modelsDirReal)) {
            projectorDirs.push(logicalParentReal);
          }
        }
      }
      if (variantFolder !== undefined || isClef2) {
        const canonicalParent = dirname(assetsRoot);
        if (canonicalParent !== assetsRoot && !isSameOrAncestorPath(canonicalParent, modelsDirReal)) {
          projectorDirs.push(canonicalParent);
        }
      }
      await append(
        names.id,
        path,
        effectiveAssetsRoot,
        modelType,
        scopeName,
        'gguf',
        splitFileId,
        (_config, id) => ggufVariant(names.stem, repoFolder, variantFolder, id),
        ggufMetadata,
        projectorDirs,
      );
    } catch (err) {
      reportFailure(err, path);
      if (debug) console.warn(`[mlx] skip ${path}: ${(err as Error).message}`);
    }
  };

  /**
   * Discover target GGUFs in the variant folders of `repoDir` (one level, no
   * dot-folders, no deeper). `claimed` when any variant holds a target file
   * name: `repoDir` is then a repository, not a model. `deadLink` when a
   * variant folder holds a weight link whose target cannot be reached.
   */
  const appendVariantGguf = async (
    repoDir: string,
    scopeName: string,
  ): Promise<{ claimed: boolean; deadLink: boolean }> => {
    const children = await readdir(repoDir, { withFileTypes: true });
    children.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    let claimed = false;
    let deadLink = false;
    for (const child of children) {
      if (child.name.startsWith('.') || (await resolveDirentKind(repoDir, child)) !== 'dir') continue;
      const variantDir = join(repoDir, child.name);
      try {
        const inventory = await modelFileInventory(variantDir);
        if (inventory.indexError !== undefined) {
          reportFailure(inventory.indexError, variantDir);
          if (debug)
            console.warn(`[mlx] index probe failed in ${variantDir}: ${(inventory.indexError as Error).message}`);
        }
        if (inventory.hasDeadWeightLink) deadLink = true;
        let suppress = false;
        try {
          suppress = await hasSuppressingSafetensors(variantDir, inventory);
        } catch (err) {
          reportFailure(err, variantDir);
          if (debug) console.warn(`[mlx] safetensors probe failed in ${variantDir}: ${(err as Error).message}`);
        }
        if (suppress) continue;
        for (const name of inventory.targetGgufs) {
          claimed = true;
          await appendGguf(name, variantDir, scopeName, scopeName, child.name);
        }
      } catch (err) {
        reportFailure(err, variantDir);
        if (debug) console.warn(`[mlx] skip ${variantDir}: ${(err as Error).message}`);
      }
    }
    return { claimed, deadLink };
  };

  for (const entry of entries) {
    // Dirent kind reflects the link itself, never the target — resolve so a
    // symlinked `.gguf` or model directory classifies by what it points at.
    const kind = await resolveDirentKind(modelsDir, entry);
    if (kind === 'file' && entry.name.toLowerCase().endsWith('.gguf') && !isGgufCompanionName(entry.name)) {
      await appendGguf(entry.name, modelsDir, basename(modelsDir), undefined, undefined);
      continue;
    }
    // Native Qwen4 GGUF loads publish tokenizer/config sidecars here, including
    // temporary directories during publication. They contain no model weights.
    if (kind !== 'dir' || entry.name.startsWith('.mlx-qwen4-assets-')) continue;
    const full = join(modelsDir, entry.name);
    try {
      const inventory = await modelFileInventory(full);
      if (inventory.indexError !== undefined) {
        reportFailure(inventory.indexError, full);
        if (debug) console.warn(`[mlx] index probe failed in ${full}: ${(inventory.indexError as Error).message}`);
      }
      const scanDirGgufs = async (): Promise<boolean> => {
        if (inventory.targetGgufs.length > 0) {
          for (const name of inventory.targetGgufs) await appendGguf(name, full, entry.name, entry.name, undefined);
          return true;
        }
        // `mlx download` keeps repo paths, so a variant folder such as
        // `<repo>/UD-Q4_K_XL/*.gguf` sits one level down. A repo with such a
        // variant is never itself a model, even with a root config.json.
        // Dot-folders are never repos: `.staging/` holds the dashboard's
        // unpublished download jobs and publish backups.
        const variants = entry.name.startsWith('.')
          ? { claimed: false, deadLink: false }
          : await appendVariantGguf(full, entry.name);
        if (variants.claimed) return true;
        if (inventory.hasGguf) return true;
        // Weights on a disk that is away: the root config.json alone must not list the folder as a model.
        if (inventory.hasDeadWeightLink || variants.deadLink) return true;
        return false;
      };
      // Prefer converted targets over retained source files or companion weights.
      // Each native GGUF variant is otherwise a separate entry. Header detection
      // also handles Qwen4 split directories with no config/tokenizer sidecars.
      if (!inventory.hasPrimarySafetensors) {
        if (await scanDirGgufs()) continue;
        if (inventory.indexError !== undefined) continue;
      }
      if (isDraftOnlyDirectory(full)) {
        if (debug) console.warn(`[mlx] skip ${full}: companion draft checkpoint is not a chat model`);
        continue;
      }
      let modelType: ModelType;
      try {
        modelType = await detectModelType(full);
      } catch (err) {
        if (inventory.hasPrimarySafetensors && errorCode(err) === 'ENOENT') {
          const shards = await resolveQwen4SafetensorsShards(full);
          if (shards !== null && (await hasUnsupportedQwen4SafetensorsWeights(shards))) {
            await scanDirGgufs();
            continue;
          }
        }
        throw err;
      }
      const decisionConfig = modelType === 'clef' ? await readModelConfig(full) : undefined;
      if (modelType === 'qwen4_exp' || (decisionConfig && matchFamily(full, decisionConfig) === 'qwen4_exp')) {
        const config = decisionConfig ?? (await readModelConfig(full));
        const shards = await resolveSupportedQwen4SafetensorsShards(full, config);
        if (shards === null) {
          if (debug) console.warn(`[mlx] skip ${full}: qwen4_exp directory has no supported safetensors weights`);
          if (inventory.hasPrimarySafetensors) {
            await scanDirGgufs();
          }
          continue;
        }
        if (decisionConfig && !(await hasClef2Tokenizer(full))) continue;
      }
      if (modelType === 'nemochonk') {
        if (!(await isCompleteNemoChonkCheckpoint(full, inventory))) {
          if (debug) console.warn(`[mlx] skip ${full}: incomplete nemochonk checkpoint`);
          continue;
        }
      }
      await append(
        entry.name,
        full,
        full,
        modelType,
        entry.name,
        'mlx',
        undefined,
        (config) => folderVariant(entry.name, config),
        undefined,
        undefined,
      );
    } catch (err) {
      reportFailure(err, full);
      if (debug) console.warn(`[mlx] skip ${full}: ${(err as Error).message}`);
    }
  }

  // A saved id (a conversation, `mlx serve --model`, the agent's default) must keep opening the same model: every
  // model that is not a split set keeps the id it had when every GGUF was named by its file (split sets too, in scan
  // order), and only then does a split set take its shorter id, where it is free.
  const take = (used: Set<string>, preferredName: string, scopeName: string): string => {
    let name = preferredName;
    if (used.has(name)) {
      name = `${scopeName}-${preferredName}`;
      let suffix = 2;
      while (used.has(name)) name = `${scopeName}-${preferredName}-${suffix++}`;
    }
    used.add(name);
    return name;
  };
  const fileIds = new Set<string>();
  const ids = found.map((f) => take(fileIds, f.splitFileId ?? f.preferredName, f.scopeName));
  const usedNames = new Set(ids.filter((_id, index) => found[index]!.splitFileId === undefined));
  const out: LocalChatModel[] = found.map(({ model, preferredName, scopeName, splitFileId, naming }, index) => {
    const name = splitFileId === undefined ? ids[index]! : take(usedNames, preferredName, scopeName);
    const { format, ...rest } = model;
    return { name, ...rest, ...naming(name), format };
  });
  settleVariants(out);
  out.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return out;
}
