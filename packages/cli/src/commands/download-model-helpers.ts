import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';

import type { ListFileEntry } from '@huggingface/hub';
import { familyDataFor, type ModelFamilyData } from '@mlx-node/lm/family-data';
import {
  ggufHeaderModelType,
  readGgufArchitecture,
  readGgufDiscoveryMetadata,
  type GgufDiscoveryMetadata,
} from '@mlx-node/lm/model-detection';
import {
  ggufProjectorChecksParent,
  ggufSplitPart,
  isGgufCompanionName,
  isGgufEngramName,
  isGgufProjectorName,
  parseGgufFileName,
  pickGgufEngramName,
  pickGgufProjector,
} from '@mlx-node/lm/model-discovery';
import { ttsComponents } from '@mlx-node/tts/catalog';

/** Attempts per file before a download gives up. */
const MAX_FETCH_ATTEMPTS = 4;

/** Base backoff; attempt N waits `BASE << (N - 1)` ms (1s, 2s, 4s). */
const RETRY_BASE_MS = 1_000;

/** Node errno values no retry can fix: the LOCAL filesystem said no. */
const PERMANENT_FS_CODES = new Set([
  'ENOSPC', // disk full
  'EDQUOT', // over quota
  'EACCES', // not permitted
  'EPERM',
  'EROFS', // read-only filesystem
  'EISDIR',
  'ENOTDIR',
  'ENAMETOOLONG',
  'EFBIG',
  'EXDEV',
]);

const PERMANENT_PROTOCOL_MESSAGES = ['Unsupported chunk version', 'Unsupported compression scheme'];

const PERMANENT_DOWNLOAD_MESSAGES = [
  'Repository config disappeared',
  'Composite models require an immutable revision',
  'Required model component',
];

/** The human-readable text of a failure, whatever shape it arrived in. */
function failureText(error: unknown): string {
  if (typeof error === 'string') return error;
  if (error instanceof Error) return error.message;
  return String(error);
}

const FLATTENED_STATUS = /^Api error with status (\d{3})\b/;

function isRetriableStatus(status: number): boolean {
  return status >= 500 || status === 429 || status === 408;
}

/** Whether a failed download step is worth repeating. */
export function isRetriableFetchError(error: unknown): boolean {
  if (typeof error !== 'string' && !(error instanceof Error)) return false;

  const text = failureText(error);
  if (PERMANENT_PROTOCOL_MESSAGES.some((m) => text.includes(m))) return false;
  if (PERMANENT_DOWNLOAD_MESSAGES.some((m) => text.includes(m))) return false;

  if (typeof error === 'string') {
    const status = FLATTENED_STATUS.exec(error);
    return status ? isRetriableStatus(Number(status[1])) : true;
  }

  const status = (error as { statusCode?: unknown }).statusCode;
  if (typeof status === 'number') return isRetriableStatus(status);

  const code = (error as NodeJS.ErrnoException).code;
  if (typeof code === 'string' && PERMANENT_FS_CODES.has(code)) return false;

  return true;
}

/** Run `attempt`, repeating it while the failure looks transient. */
export async function withRetries<T>(what: string, attempt: () => Promise<T>): Promise<T> {
  for (let n = 1; ; n++) {
    try {
      return await attempt();
    } catch (error) {
      if (n >= MAX_FETCH_ATTEMPTS || !isRetriableFetchError(error)) throw error;
      const waitMs = RETRY_BASE_MS << (n - 1);
      const status = (error as { statusCode?: unknown }).statusCode;
      const reason = typeof status === 'number' ? `HTTP ${status}` : failureText(error);
      console.warn(`    ${what} failed (${reason}); retry ${n}/${MAX_FETCH_ATTEMPTS - 1} in ${waitMs}ms`);
      await new Promise((resolve) => setTimeout(resolve, waitMs));
    }
  }
}

export const CORE_FILES = [
  'LICENSE',
  'LICENSE.md',
  'README.md',
  'config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.json',
  'merges.txt',
];

export const ASSET_SIDECAR_CANDIDATES = [
  'config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'chat_template.jinja',
  'generation_config.json',
  'preprocessor_config.json',
  'video_preprocessor_config.json',
  'processor_config.json',
];

/** Convert a simple glob pattern (with * wildcards) to a RegExp */
export function globToRegex(pattern: string): RegExp {
  const escaped = pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*');
  return new RegExp(`^${escaped}$`, 'i');
}

/** Check if a filename matches any of the glob patterns */
export function matchesAnyGlob(filename: string, patterns: RegExp[]): boolean {
  return patterns.some((re) => re.test(filename));
}

export interface GgufProjectorPlan {
  /** Repo paths the selection gains, each with the weight it serves. */
  readonly add: readonly { readonly path: string; readonly weight: string }[];
  /**
   * Weights whose loader takes a projector and get none, with the names tied at the best precision, and the projector
   * names in the folder when none of them names a precision the loader ranks.
   */
  readonly without: readonly {
    readonly weight: string;
    readonly tied: readonly string[];
    readonly unranked: readonly string[];
  }[];
  /**
   * Weights whose selection already includes multiple tied projectors at the best precision in the matched folder:
   * downloading all of them would leave an ambiguous checkpoint the native loader refuses.
   */
  readonly conflicts: readonly {
    readonly weight: string;
    readonly tied: readonly string[];
  }[];
}

/**
 * The vision projector each GGUF target's loader pairs from its own repo folder (or its parent folder when
 * {@link ggufProjectorChecksParent} is true and the weight's folder holds no compatible ranked projector;
 * {@link pickGgufProjector}), added to the selection unless the selection already holds a compatible projector in the
 * matched folder. `architectures[i]` is the header architecture of `targets[i]`.
 */
export function planGgufProjectors(
  targets: readonly (readonly string[])[],
  architectures: readonly string[],
  repoPaths: readonly string[],
  selectedPaths: readonly string[],
): GgufProjectorPlan {
  const add: { path: string; weight: string }[] = [];
  const without: { weight: string; tied: readonly string[]; unranked: readonly string[] }[] = [];
  const conflicts: { weight: string; tied: readonly string[] }[] = [];
  const taken = new Set<string>();
  const inspectFolder = (folder: string, arch: string, weight: string) => {
    const inFolder = (path: string): boolean => dirname(path) === folder;
    const selectedInFolder = [
      ...new Set(selectedPaths.filter((path) => inFolder(path) && isGgufProjectorName(basename(path)))),
    ];
    if (selectedInFolder.length > 0) {
      const selectedChoice = pickGgufProjector(
        arch,
        basename(weight),
        selectedInFolder.map((path) => basename(path)),
      );
      if (selectedChoice === undefined) return { kind: 'unsupported' as const };
      if (selectedChoice.name !== undefined) {
        return { kind: 'already-selected' as const };
      }
      if (selectedChoice.tied.length > 0) {
        const tied = selectedChoice.tied.map(
          (name) => selectedInFolder.find((path) => basename(path) === name) ?? name,
        );
        return { kind: 'selected-tie' as const, tied };
      }
    }
    const siblings = repoPaths.filter(inFolder);
    const choice = pickGgufProjector(
      arch,
      basename(weight),
      siblings.map((path) => basename(path)),
    );
    if (choice === undefined) return { kind: 'unsupported' as const };
    const path = siblings.find((sibling) => basename(sibling) === choice.name);
    if (path !== undefined) return { kind: 'picked' as const, path };
    const unranked =
      choice.tied.length > 0
        ? []
        : siblings.map((sibling) => basename(sibling)).filter((name) => isGgufProjectorName(name));
    return { kind: 'none' as const, tied: choice.tied, unranked };
  };
  for (const [index, target] of targets.entries()) {
    const weight = target[0];
    const arch = architectures[index];
    const folder = dirname(weight);
    let result = inspectFolder(folder, arch, weight);
    if (result.kind === 'none' && result.tied.length === 0 && ggufProjectorChecksParent(arch) && folder !== '.') {
      const parentFolder = dirname(folder);
      if (parentFolder !== folder) {
        const parentResult = inspectFolder(parentFolder, arch, weight);
        if (parentResult.kind === 'none') {
          result =
            parentResult.tied.length > 0
              ? parentResult
              : {
                  kind: 'none' as const,
                  tied: [],
                  unranked: [...new Set([...result.unranked, ...parentResult.unranked])],
                };
        } else {
          result = parentResult;
        }
      }
    }
    if (result.kind === 'already-selected' || result.kind === 'unsupported') continue;
    if (result.kind === 'selected-tie') {
      conflicts.push({ weight, tied: result.tied });
    } else if (result.kind === 'picked') {
      if (!taken.has(result.path)) {
        taken.add(result.path);
        add.push({ path: result.path, weight });
      }
    } else {
      without.push({ weight, tied: result.tied, unranked: result.unranked });
    }
  }
  return { add, without, conflicts };
}

/**
 * Whether a glob run over a folder that holds every glob-matched file still lacks a vision projector the run would add
 * ({@link planGgufProjectors}), judged by the header architecture of each selected weight already on disk. A weight
 * whose header cannot be read asks for none: its load fails before any projector.
 */
export async function globSetLacksProjector(
  outputDir: string,
  localFiles: readonly string[],
  remotePaths: readonly string[],
  globPatterns: readonly string[],
): Promise<boolean> {
  const globs = globPatterns.map(globToRegex);
  const selected = remotePaths.filter((path) => matchesAnyGlob(basename(path), globs) || matchesAnyGlob(path, globs));
  const local = new Set(localFiles);
  const hasLocal = (path: string): boolean =>
    path.includes('/') ? local.has(path) || existsSync(join(outputDir, path)) : local.has(path);
  for (const weight of selected) {
    const name = basename(weight);
    if (!name.toLowerCase().endsWith('.gguf') || isGgufCompanionName(name)) continue;
    if ((ggufSplitPart(name)?.part ?? 1) !== 1) continue;
    const architecture = await readGgufArchitecture(join(outputDir, weight)).catch(() => undefined);
    if (architecture === undefined) continue;
    const { add, conflicts } = planGgufProjectors([[weight]], [architecture], remotePaths, selected);
    if (conflicts.length > 0 || add.some(({ path }) => !hasLocal(path))) return true;
  }
  return false;
}

/** Direct child of `tokenizer-compat/` carrying a HF-compatible tokenizer or chat template (e.g. Qwen4 NVFP4). */
export function isCompatTokenizerPath(path: string): boolean {
  if (!path.startsWith('tokenizer-compat/')) return false;
  const rel = path.slice('tokenizer-compat/'.length);
  return !rel.includes('/') && (rel.endsWith('.json') || rel.endsWith('.jinja'));
}

/** Direct child of `alignment_tokenizer/` carrying Cohere-ASR v2 CTC alignment tokenizer assets. */
export function isAlignmentTokenizerPath(path: string): boolean {
  if (!path.startsWith('alignment_tokenizer/')) return false;
  const rel = path.slice('alignment_tokenizer/'.length);
  return !rel.includes('/') && rel.endsWith('.json');
}

/**
 * Verify that an `alignment_tokenizer/*.json` file on disk is a regular file containing
 * valid JSON (and for `alignment_tokenizer/tokenizer.json`, a non-empty tokenizer object
 * with a `model` section) so truncated/corrupt local copies never bypass repair.
 */
export function isValidAlignmentTokenizerJson(outputDir: string, relPath: string): boolean {
  try {
    const fullPath = join(outputDir, relPath);
    const st = statSync(fullPath);
    if (!st.isFile() || st.size === 0) return false;
    const parsed: unknown = JSON.parse(readFileSync(fullPath, 'utf8'));
    if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return false;
    if (relPath === 'alignment_tokenizer/tokenizer.json') {
      const model = (parsed as Record<string, unknown>).model;
      if (model === null || typeof model !== 'object' || Array.isArray(model)) return false;
      const m = model as Record<string, unknown>;
      if (typeof m.type !== 'string' || m.type.length === 0) return false;
      if (m.vocab === null || typeof m.vocab !== 'object') return false;
      if (m.type === 'BPE' && !Array.isArray(m.merges)) return false;
      return true;
    }
    return true;
  } catch {
    return false;
  }
}

/**
 * Whether an installed directory satisfies Cohere-ASR v2's alignment tokenizer requirement
 * locally (for unchanged-revision short-circuit). Returns `true` for non-Cohere models or
 * Cohere checkpoints without `alignment_head_config`.
 */
export function hasCertifiedLocalAlignmentTokenizer(outputDir: string, markerFiles: readonly string[]): boolean {
  let needsAlignmentTokenizer = false;
  try {
    const localCfg = JSON.parse(readFileSync(join(outputDir, 'config.json'), 'utf8')) as {
      model_type?: unknown;
      alignment_head_config?: unknown;
    };
    needsAlignmentTokenizer = localCfg.model_type === 'cohere_asr_v2' && Boolean(localCfg.alignment_head_config);
  } catch {
    return true;
  }
  if (!needsAlignmentTokenizer) return true;
  if (!markerFiles.includes('alignment_tokenizer/tokenizer.json')) return false;
  const trackedAlignFiles = markerFiles.filter(isAlignmentTokenizerPath);
  return (
    trackedAlignFiles.length > 0 && trackedAlignFiles.every((rel) => isValidAlignmentTokenizerJson(outputDir, rel))
  );
}

/**
 * Whether root `tiktoken.model` should be selected automatically for a repo:
 * only when the repo ships root `tiktoken.model` and has neither `tokenizer.json`
 * nor `tokenizer-compat/tokenizer.json` (e.g. `Cloudflare/clef-2`, `Brooooooklyn/Clef-2-GGUF`).
 * Repos like `RadixArk/Qwen4-35B-A3B-NVFP4` ship both `tiktoken.model` and
 * `tokenizer-compat/tokenizer.json` and must not pull the unused tiktoken file.
 */
export function shouldIncludeTiktokenModel(remotePaths: readonly string[]): boolean {
  let hasTiktoken = false;
  for (const path of remotePaths) {
    if (path === 'tokenizer.json' || path === 'tokenizer-compat/tokenizer.json') return false;
    if (path === 'tiktoken.model') hasTiktoken = true;
  }
  return hasTiktoken;
}

/** Root-default selection plus compat tokenizer assets and nested files already claimed by a prior marker. */
export function isDefaultModelDownloadPath(path: string, previouslyTracked: ReadonlySet<string>): boolean {
  if (previouslyTracked.has(path)) return true;
  if (isCompatTokenizerPath(path)) return true;
  if (isAlignmentTokenizerPath(path)) return true;
  if (path.includes('/')) return false;
  return (
    CORE_FILES.includes(path) ||
    path === 'codec.pth' ||
    path.endsWith('.safetensors') ||
    path.endsWith('.json') ||
    path.endsWith('.pdiparams') ||
    path.endsWith('.yml') ||
    path.endsWith('.gguf') ||
    path.endsWith('.jinja')
  );
}

/** Pre-flight check: does `outputDir` already hold a complete model download? */
export function isModelAlreadyDownloaded(
  outputDir: string,
  files: string[],
  excludedPaths: ReadonlySet<string> = new Set(),
): boolean {
  const fileSet = new Set(files.filter((file) => !excludedPaths.has(file)));
  const hasConfig = fileSet.has('config.json');
  if (!hasConfig) return false;
  try {
    const config = JSON.parse(readFileSync(join(outputDir, 'config.json'), 'utf8')) as { model_type?: unknown };
    if (config.model_type === 'fish_qwen3_omni' && !fileSet.has('codec.safetensors') && !fileSet.has('codec.pth')) {
      return false;
    }
    for (const component of ttsComponents(config)) {
      const path = join(outputDir, component);
      const prefix = `${component}/`;
      const excluded = new Set(
        [...excludedPaths].filter((file) => file.startsWith(prefix)).map((file) => file.slice(prefix.length)),
      );
      if (!isModelAlreadyDownloaded(path, readdirSync(path), excluded)) return false;
    }
  } catch {
    return false;
  }

  const hasSingleModel = fileSet.has('model.safetensors') || fileSet.has('weights.safetensors');
  const hasPaddleModel = fileSet.has('inference.pdiparams');
  if (hasSingleModel || hasPaddleModel) return true;

  const hasShardedModel = fileSet.has('model.safetensors.index.json');
  if (!hasShardedModel) return false;

  let parsed: unknown;
  try {
    const raw = readFileSync(join(outputDir, 'model.safetensors.index.json'), 'utf8');
    parsed = JSON.parse(raw);
  } catch {
    return false;
  }
  const weightMap =
    parsed && typeof parsed === 'object' && 'weight_map' in parsed
      ? (parsed as { weight_map?: unknown }).weight_map
      : undefined;
  if (!weightMap || typeof weightMap !== 'object') return false;

  const shardFilenames = new Set<string>();
  for (const value of Object.values(weightMap as Record<string, unknown>)) {
    if (typeof value === 'string') shardFilenames.add(value);
  }
  if (shardFilenames.size === 0) return false;

  for (const shard of shardFilenames) {
    if (excludedPaths.has(shard) || !existsSync(join(outputDir, shard))) return false;
  }
  return true;
}

/** Pre-flight check: do any files in `outputDir` actually match the user's glob patterns? */
export function isGlobVariantPresent(files: string[], globPatterns: string[]): boolean {
  if (globPatterns.length === 0) return false;
  const globs = globPatterns.map(globToRegex);
  return files.some((f) => matchesAnyGlob(f, globs));
}

/** Pre-flight check: is the user's glob-filtered download complete? */
export function isGlobMatchedSetComplete(localFiles: string[], remoteFiles: string[], globPatterns: string[]): boolean {
  if (globPatterns.length === 0) return false;
  if (remoteFiles.length === 0) return false;
  const globs = globPatterns.map(globToRegex);
  const localSet = new Set(localFiles);
  let matched = 0;
  for (const remote of remoteFiles) {
    const base = remote.split('/').pop() ?? remote;
    if (!matchesAnyGlob(base, globs) && !matchesAnyGlob(remote, globs)) continue;
    matched++;
    if (!localSet.has(base)) return false;
  }
  if (matched === 0) return false;
  return true;
}

/** Pre-flight check: is a no-glob GGUF download complete? */
export function isGgufRepoComplete(localFiles: string[], remoteFiles: string[]): boolean {
  if (remoteFiles.length === 0) return false;
  const remoteGguf = remoteFiles.filter((f) => f.endsWith('.gguf'));
  if (remoteGguf.length === 0) return false;
  const localSet = new Set(localFiles);
  for (const remote of remoteGguf) {
    const base = remote.split('/').pop() ?? remote;
    if (!localSet.has(base)) return false;
  }
  return true;
}

/** Per-file check inside the download loop: is `destPath` already a complete copy of the remote `file`? */
export function isLocalCopyComplete(destPath: string, expectedSize: number): boolean {
  if (!existsSync(destPath)) return false;
  if (expectedSize <= 0) return true;
  try {
    return statSync(destPath).size === expectedSize;
  } catch {
    return false;
  }
}

/** Root-level sidecar entries found in an assetsRepo listing. */
export function pickAssetSidecars(allFiles: ListFileEntry[]): ListFileEntry[] {
  const byName = new Map(allFiles.filter((file) => !file.path.includes('/')).map((file) => [file.path, file]));
  return ASSET_SIDECAR_CANDIDATES.flatMap((name) => {
    const file = byName.get(name);
    return file === undefined ? [] : [file];
  });
}

/** Does `file` name a weight artifact a loader can open (companions/projectors do not count)? */
export function isLoadableWeightFile(file: string): boolean {
  return (
    file.endsWith('.safetensors') ||
    file.endsWith('.pdiparams') ||
    (file.endsWith('.gguf') && !isGgufCompanionName(basename(file)))
  );
}

export interface GgufLoadEntry {
  /** Repo-relative path a loader opens: the single file, or shard 00001 of a split set. */
  readonly path: string;
  /** Shard count declared by the file name; 1 for a single file. */
  readonly shards: number;
  /** Distinct shards of the set present in the selection; equals `shards` when the set is complete. */
  readonly present: number;
  /** Path without the `.gguf` and `-NNNNN-of-NNNNN` suffixes. */
  readonly stem: string;
}

/** Collapse every split set to one entry: loaders and converters open one file, never each shard. */
export function ggufLoadEntries(weightFiles: readonly string[]): GgufLoadEntry[] {
  const order: string[] = [];
  const sets = new Map<string, { stem: string; shards: number; ordinals: Map<number, string> }>();
  for (const path of weightFiles) {
    const name = parseGgufFileName(path);
    if (name === undefined) continue;
    const { stem, shards } = name;
    const key = `${stem.toLowerCase()}\0${shards}`;
    let set = sets.get(key);
    if (set === undefined) {
      set = { stem, shards, ordinals: new Map() };
      sets.set(key, set);
      order.push(key);
    }
    set.ordinals.set(name.ordinal, path);
  }
  return order.map((key) => {
    const { stem, shards, ordinals } = sets.get(key)!;
    const first = ordinals.get(1) ?? `${stem}-00001-of-${String(shards).padStart(5, '0')}.gguf`;
    const present = [...ordinals.keys()].filter((ordinal) => ordinal >= 1 && ordinal <= shards).length;
    return { path: first, shards, present, stem };
  });
}

/** The family whose native loader opens this GGUF directly, if any. */
function directGgufFamily(
  metadata: Pick<GgufDiscoveryMetadata, 'architecture' | 'isQwen3NonDense'> | undefined,
  shards: number,
): ModelFamilyData | undefined {
  if (metadata === undefined) return undefined;
  const modelType = ggufHeaderModelType(metadata);
  if (modelType === undefined) return undefined;
  const family = familyDataFor(modelType);
  if (family === undefined || (shards > 1 && !family.ggufDiscovery?.split)) return undefined;
  return family;
}

function isRegularFileSync(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

function pickEngramInDir(engramDir: string): { found: boolean; name: string | undefined } {
  let names: string[];
  try {
    names = readdirSync(engramDir);
  } catch {
    return { found: false, name: undefined };
  }
  const candidates = names.filter((name) => isGgufEngramName(name) && isRegularFileSync(join(engramDir, name)));
  if (candidates.length === 0) return { found: false, name: undefined };
  return { found: true, name: pickGgufEngramName(candidates) };
}

function findEngramSidecarOnDisk(fullPath: string, outputDir: string): string | undefined {
  const folder = resolve(dirname(fullPath));
  const root = resolve(outputDir);
  const dirs = [join(folder, 'engram')];
  if (folder !== root) {
    const parent = dirname(folder);
    if (parent !== folder) dirs.push(join(parent, 'engram'));
  }
  for (const engramDir of dirs) {
    const result = pickEngramInDir(engramDir);
    if (!result.found) continue;
    return result.name === undefined ? undefined : join(engramDir, result.name);
  }
  return undefined;
}

function hasSplitPrefixOrdinals(weightFiles: readonly string[], entry: GgufLoadEntry): boolean {
  if (entry.shards < 2 || entry.present !== entry.shards - 1) return false;
  const targetStem = entry.stem.toLowerCase();
  const ordinals = new Set<number>();
  for (const path of weightFiles) {
    const parsed = parseGgufFileName(path);
    if (parsed !== undefined && parsed.shards === entry.shards && parsed.stem.toLowerCase() === targetStem) {
      ordinals.add(parsed.ordinal);
    }
  }
  for (let part = 1; part < entry.shards; part++) {
    if (!ordinals.has(part)) return false;
  }
  return true;
}

/**
 * Post-download guidance for a GGUF selection. Families listed with
 * `ggufArchitectures` load the file directly. `mlx convert` reads one file, so
 * converting a split set shard by shard yields a model with one shard's tensors.
 */
export async function ggufNextSteps(outputDir: string, weightFiles: readonly string[]): Promise<string[]> {
  const entries = ggufLoadEntries(weightFiles);
  const mlxOutput = (entry: GgufLoadEntry): string =>
    entries.length === 1 ? `${outputDir}-mlx` : `${outputDir}-mlx-${entry.stem.replaceAll('/', '-').toLowerCase()}`;
  const incomplete: string[] = [];
  const direct: string[] = [];
  const merge: string[] = [];
  const convert: string[] = [];
  for (const entry of entries) {
    const fullPath = join(outputDir, entry.path);
    const finalShardPath =
      entry.shards >= 2
        ? join(
            outputDir,
            `${entry.stem}-${String(entry.shards).padStart(5, '0')}-of-${String(entry.shards).padStart(5, '0')}.gguf`,
          )
        : undefined;
    const finalShardOnDisk = finalShardPath !== undefined && isRegularFileSync(finalShardPath);
    const engramSidecar =
      entry.present < entry.shards && hasSplitPrefixOrdinals(weightFiles, entry)
        ? findEngramSidecarOnDisk(fullPath, outputDir)
        : undefined;
    if (entry.present < entry.shards && engramSidecar === undefined) {
      incomplete.push(`  ${join(outputDir, entry.stem)}: ${entry.present} of ${entry.shards} shards selected`);
      continue;
    }
    const metadata = await readGgufDiscoveryMetadata(fullPath).catch(() => undefined);
    const family = directGgufFamily(metadata, entry.shards);
    if (family !== undefined) {
      const detail =
        engramSidecar !== undefined
          ? finalShardOnDisk
            ? ` (reads ${basename(finalShardPath)} beside it; remove ${basename(finalShardPath)} to use ${basename(engramSidecar)})`
            : entry.shards > 2
              ? ` (reads the other ${entry.shards - 2} shard(s) and ${basename(engramSidecar)})`
              : ` (pairs with ${basename(engramSidecar)})`
          : entry.shards > 1
            ? ` (reads the other ${entry.shards - 1} shard(s) beside it)`
            : '';
      direct.push(`  ${fullPath}${detail}`);
      const folder = dirname(fullPath);
      if (
        family.ggufDiscovery?.requiresAssets &&
        !(existsSync(join(folder, 'config.json')) && existsSync(join(folder, 'tokenizer.json')))
      ) {
        direct.push(
          resolve(folder) === resolve(outputDir)
            ? `    needs config.json and tokenizer.json in ${folder}: run again with --assets-repo <base-model repo>`
            : `    needs config.json and tokenizer.json in ${folder}: copy them there from the base-model repo`,
        );
      }
    } else if (entry.present < entry.shards) {
      incomplete.push(`  ${join(outputDir, entry.stem)}: ${entry.present} of ${entry.shards} shards selected`);
    } else if (entry.shards > 1) {
      const merged = join(outputDir, `${entry.stem}.gguf`);
      merge.push(`  llama-gguf-split --merge ${fullPath} ${merged}`);
      merge.push(`  mlx convert -i ${merged} -o ${mlxOutput(entry)}`);
    } else {
      convert.push(`  mlx convert -i ${fullPath} -o ${mlxOutput(entry)}`);
    }
  }
  const lines: string[] = [];
  if (incomplete.length > 0)
    lines.push('Incomplete split GGUF (select every shard to load or convert it):', ...incomplete);
  if (direct.length > 0) lines.push('Load directly (no conversion needed):', ...direct);
  if (merge.length > 0) lines.push('Split GGUF with no split-aware loader: merge the shards, then convert:', ...merge);
  if (convert.length > 0) lines.push('To convert GGUF to MLX SafeTensors format:', ...convert);
  return lines;
}
