import {
  closeSync,
  constants,
  existsSync,
  fstatSync,
  lstatSync,
  openSync,
  readdirSync,
  readFileSync,
  realpathSync,
  statSync,
} from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';

import type { ListFileEntry } from '@huggingface/hub';
import { familyDataFor, matchFamily, type ModelFamilyData } from '@mlx-node/lm/family-data';
import {
  isValidMuseDFlashGgufSync,
  parseMuseTargetGeometryFromConfig,
  type MuseDFlashTargetGeometry,
} from '@mlx-node/lm/gguf-metadata';
import {
  ggufHeaderModelType,
  readGgufArchitecture,
  readGgufDiscoveryMetadata,
  type GgufDiscoveryMetadata,
} from '@mlx-node/lm/model-detection';
import {
  collectNemoChonkSplitShardGroups,
  ggufProjectorChecksParent,
  ggufSplitPart,
  isGgufCompanionName,
  isGgufDraftName,
  isGgufEngramName,
  isGgufProjectorName,
  parseGgufFileName,
  pickGgufDraft,
  pickGgufEngramName,
  pickGgufProjector,
  type NemoChonkSplitShardGroup,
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
  'params.json',
  'tekken.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.json',
  'merges.txt',
];

export const ASSET_SIDECAR_CANDIDATES = [
  'config.json',
  'params.json',
  'tekken.json',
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

export interface GgufDraftConflict {
  readonly weight: string;
  readonly tied: readonly string[];
}

export interface GgufDraftPlan {
  /** Repo paths the selection gains, each with the weight it serves. */
  readonly add: readonly { readonly path: string; readonly weight: string }[];
  /**
   * Weights whose loader takes a DFlash draft and get none, with the repo paths tied at the best precision when
   * ambiguous.
   */
  readonly without: readonly {
    readonly weight: string;
    readonly tied: readonly string[];
  }[];
  /**
   * Weights whose selection already includes multiple tied drafts at the best precision: downloading all of them would
   * leave an ambiguous checkpoint the native loader refuses.
   */
  readonly conflicts: readonly GgufDraftConflict[];
}

const DRAFT_SCAN_SUBDIRS = ['dflash', 'draft'] as const;

function relativeToFolder(path: string, folder: string): string | undefined {
  if (folder === '.') return path;
  const prefix = `${folder}/`;
  return path.startsWith(prefix) ? path.slice(prefix.length) : undefined;
}

function resolveInFolder(rel: string, folder: string): string {
  return folder === '.' ? rel : `${folder}/${rel}`;
}

/**
 * List existing valid DFlash draft GGUF files currently on disk in each target's folder and its `dflash/` and `draft/`
 * subdirectories, returned as sorted unique repo-relative paths.
 *
 * Matches native `muse_glimmer_native_draft` eligibility: skips unreadable/corrupt, non-DFlash, malformed, or
 * target-incompatible local files and deduplicates symlink aliases that resolve to the same canonical file within a
 * target folder. For each target folder, prefers `<folder>/config.json` when present and valid, falling back to
 * `opts.targetGeometry`.
 */
export function listExistingGgufDrafts(
  outputDir: string,
  targets: readonly (readonly string[])[],
  opts?: {
    readonly pruneSet?: ReadonlySet<string>;
    readonly preferredPaths?: ReadonlySet<string>;
    readonly targetGeometry?: MuseDFlashTargetGeometry | null;
  },
): string[] {
  const folders = new Set<string>();
  for (const target of targets) {
    if (target.length > 0) folders.add(dirname(target[0]));
  }
  const pruneSet = opts?.pruneSet;
  const preferredPaths = opts?.preferredPaths;
  const fallbackGeometry = opts?.targetGeometry ?? null;
  const found = new Set<string>();
  for (const folder of folders) {
    const folderDir = folder === '.' ? outputDir : join(outputDir, folder);
    const localConfig = readJsonConfigObjectSync(folderDir, 'config.json');
    const folderGeometry =
      (localConfig !== undefined ? parseMuseTargetGeometryFromConfig(localConfig) : null) ?? fallbackGeometry;
    // Deduplicate symlink aliases per target folder while retaining the highest-ranked
    // alias (or an alias already in `preferredPaths` on a same-tier tie).
    const byCanonical = new Map<string, { readonly rel: string; readonly repoRel: string }>();
    const scanDir = (subdir?: string): void => {
      const dir = subdir === undefined ? folderDir : join(folderDir, subdir);
      let entries: string[];
      try {
        entries = readdirSync(dir).sort();
      } catch {
        return;
      }
      for (const name of entries) {
        if (!isGgufDraftName(name)) continue;
        const rel = subdir === undefined ? name : `${subdir}/${name}`;
        const repoRel = resolveInFolder(rel, folder);
        if (pruneSet?.has(repoRel)) continue;
        const fullPath = join(dir, name);
        if (!isRegularFileSync(fullPath)) continue;
        if (!isValidMuseDFlashGgufSync(fullPath, folderGeometry)) continue;
        let canonical: string;
        try {
          canonical = realpathSync(fullPath);
        } catch {
          canonical = resolve(fullPath);
        }
        const existing = byCanonical.get(canonical);
        if (existing === undefined) {
          byCanonical.set(canonical, { rel, repoRel });
          continue;
        }
        const winner = pickGgufDraft('muse-glimmer', '', [existing.rel, rel]);
        if (winner?.name === rel) {
          byCanonical.set(canonical, { rel, repoRel });
        } else if (
          winner?.name === undefined &&
          preferredPaths?.has(repoRel) &&
          !preferredPaths.has(existing.repoRel)
        ) {
          byCanonical.set(canonical, { rel, repoRel });
        }
      }
    };
    scanDir();
    for (const subdir of DRAFT_SCAN_SUBDIRS) {
      scanDir(subdir);
    }
    for (const { repoRel } of byCanonical.values()) {
      found.add(repoRel);
    }
  }
  return [...found].sort();
}

/**
 * Check a candidate post-download file set (e.g. newly selected files plus surviving on-disk drafts) for same-tier
 * DFlash draft ambiguity that native discovery would reject.
 */
export function findGgufDraftConflicts(
  targets: readonly (readonly string[])[],
  architectures: readonly string[],
  candidatePaths: readonly string[],
): GgufDraftConflict[] {
  const conflicts: GgufDraftConflict[] = [];
  for (const [index, target] of targets.entries()) {
    const weight = target[0];
    const arch = architectures[index];
    const folder = dirname(weight);
    const rels = candidatePaths
      .map((path) => relativeToFolder(path, folder))
      .filter((rel): rel is string => rel !== undefined && isGgufDraftName(basename(rel)));
    const choice = pickGgufDraft(arch, basename(weight), rels);
    if (choice !== undefined && choice.name === undefined && choice.tied.length > 0) {
      conflicts.push({
        weight,
        tied: choice.tied.map((rel) => resolveInFolder(rel, folder)),
      });
    }
  }
  return conflicts;
}

/**
 * The DFlash draft companion each GGUF target's loader pairs from its own repo folder and its `dflash/` and `draft/`
 * subdirectories ({@link pickGgufDraft}), added to the selection unless the selection already holds a draft companion
 * in those folders. `architectures[i]` is the header architecture of `targets[i]`.
 */
export function planGgufDrafts(
  targets: readonly (readonly string[])[],
  architectures: readonly string[],
  repoPaths: readonly string[],
  selectedPaths: readonly string[],
): GgufDraftPlan {
  const add: { path: string; weight: string }[] = [];
  const without: { weight: string; tied: readonly string[] }[] = [];
  const conflicts: { weight: string; tied: readonly string[] }[] = [];
  const taken = new Set<string>();
  for (const [index, target] of targets.entries()) {
    const weight = target[0];
    const arch = architectures[index];
    const folder = dirname(weight);
    const selectedRels = selectedPaths
      .map((path) => relativeToFolder(path, folder))
      .filter((rel): rel is string => rel !== undefined && isGgufDraftName(basename(rel)));
    const selectedChoice = pickGgufDraft(arch, basename(weight), selectedRels);
    if (selectedChoice === undefined) continue;
    if (selectedChoice.name !== undefined) continue;
    if (selectedChoice.tied.length > 0) {
      conflicts.push({
        weight,
        tied: selectedChoice.tied.map((rel) => resolveInFolder(rel, folder)),
      });
      continue;
    }
    const repoRels = repoPaths
      .map((path) => relativeToFolder(path, folder))
      .filter((rel): rel is string => rel !== undefined);
    const choice = pickGgufDraft(arch, basename(weight), repoRels);
    if (choice === undefined) continue;
    if (choice.name !== undefined) {
      const repoPath = resolveInFolder(choice.name, folder);
      if (!taken.has(repoPath)) {
        taken.add(repoPath);
        add.push({ path: repoPath, weight });
      }
    } else {
      without.push({
        weight,
        tied: choice.tied.map((rel) => resolveInFolder(rel, folder)),
      });
    }
  }
  return { add, without, conflicts };
}

/**
 * Discover surviving non-companion GGUF target weights (single files or shard 1 of split sets) currently on disk in
 * the target directories affected by `draftPaths` (each draft's folder and, for `dflash/` / `draft/` subdirectories,
 * its parent folder), excluding any path in `pruneSet` or already listed in `knownTargetWeights`. Reads each surviving
 * target's `general.architecture` from its local GGUF header.
 */
export async function listExistingGgufTargetsForDrafts(
  outputDir: string,
  draftPaths: readonly string[],
  pruneSet: ReadonlySet<string> = new Set(),
  knownTargetWeights: ReadonlySet<string> = new Set(),
): Promise<{
  readonly targets: readonly (readonly string[])[];
  readonly architectures: readonly string[];
}> {
  const targetFolders = new Set<string>();
  for (const draftPath of draftPaths) {
    if (!isGgufDraftName(basename(draftPath))) continue;
    const folder = dirname(draftPath);
    targetFolders.add(folder);
    if (folder !== '.' && (DRAFT_SCAN_SUBDIRS as readonly string[]).includes(basename(folder))) {
      targetFolders.add(dirname(folder));
    }
  }
  const seen = new Set(knownTargetWeights);
  const targets: (readonly string[])[] = [];
  const architectures: string[] = [];
  for (const folder of [...targetFolders].sort()) {
    const dir = folder === '.' ? outputDir : join(outputDir, folder);
    let entries: string[];
    try {
      entries = readdirSync(dir).sort();
    } catch {
      continue;
    }
    for (const name of entries) {
      if (!name.toLowerCase().endsWith('.gguf') || isGgufCompanionName(name)) continue;
      if ((ggufSplitPart(name)?.part ?? 1) !== 1) continue;
      const relPath = resolveInFolder(name, folder);
      if (pruneSet.has(relPath) || seen.has(relPath)) continue;
      const fullPath = join(dir, name);
      if (!isRegularFileSync(fullPath)) continue;
      const architecture = await readGgufArchitecture(fullPath).catch(() => undefined);
      if (architecture === undefined) continue;
      seen.add(relPath);
      targets.push([relPath]);
      architectures.push(architecture);
    }
  }
  return { targets, architectures };
}

/**
 * Check a planned download's post-download DFlash draft state (planned files plus surviving on-disk drafts) against
 * the union of selected targets and any surviving already-installed GGUF targets in directories touched by planned
 * drafts. Catches draft-only glob runs (where `selectedTargets` is empty) as well as multi-target directories where a
 * surviving target would become ambiguous after copying.
 */
export async function findPostDownloadGgufDraftConflicts(opts: {
  readonly outputDir: string;
  readonly selectedTargets: readonly (readonly string[])[];
  readonly selectedArchitectures: readonly string[];
  readonly plannedPaths: readonly string[];
  readonly pruneList?: readonly string[];
  readonly targetGeometry?: MuseDFlashTargetGeometry | null;
}): Promise<GgufDraftConflict[]> {
  const pruneSet = new Set(opts.pruneList ?? []);
  const plannedDrafts = opts.plannedPaths.filter((path) => isGgufDraftName(basename(path)));
  if (opts.selectedTargets.length === 0 && plannedDrafts.length === 0) {
    return [];
  }
  const targets: (readonly string[])[] = [...opts.selectedTargets];
  const architectures: string[] = [...opts.selectedArchitectures];
  if (plannedDrafts.length > 0) {
    const knownWeights = new Set(
      opts.selectedTargets.map((target) => target[0]).filter((weight): weight is string => weight !== undefined),
    );
    const installed = await listExistingGgufTargetsForDrafts(opts.outputDir, plannedDrafts, pruneSet, knownWeights);
    targets.push(...installed.targets);
    architectures.push(...installed.architectures);
  }
  if (targets.length === 0) {
    return [];
  }
  const survivingExistingDrafts = listExistingGgufDrafts(opts.outputDir, targets, {
    pruneSet,
    preferredPaths: new Set(opts.plannedPaths),
    targetGeometry: opts.targetGeometry,
  });
  return findGgufDraftConflicts(targets, architectures, [...opts.plannedPaths, ...survivingExistingDrafts]);
}

/**
 * Whether a glob run over a folder that holds every glob-matched file still lacks a DFlash draft companion the run
 * would add ({@link planGgufDrafts}) or would create a post-download draft ambiguity against an installed target
 * ({@link findPostDownloadGgufDraftConflicts}), judged by local GGUF header architectures.
 */
export async function globSetLacksDraft(
  outputDir: string,
  localFiles: readonly string[],
  remotePaths: readonly string[],
  globPatterns: readonly string[],
  targetGeometry?: MuseDFlashTargetGeometry | null,
): Promise<boolean> {
  const globs = globPatterns.map(globToRegex);
  const selected = remotePaths.filter((path) => matchesAnyGlob(basename(path), globs) || matchesAnyGlob(path, globs));
  const local = new Set(localFiles);
  const hasLocal = (path: string): boolean =>
    path.includes('/') ? local.has(path) || existsSync(join(outputDir, path)) : local.has(path);
  const selectedTargets: (readonly string[])[] = [];
  const selectedArchitectures: string[] = [];
  const addedDrafts: string[] = [];
  for (const weight of selected) {
    const name = basename(weight);
    if (!name.toLowerCase().endsWith('.gguf') || isGgufCompanionName(name)) continue;
    if ((ggufSplitPart(name)?.part ?? 1) !== 1) continue;
    const architecture = await readGgufArchitecture(join(outputDir, weight)).catch(() => undefined);
    if (architecture === undefined) continue;
    selectedTargets.push([weight]);
    selectedArchitectures.push(architecture);
    const { add, conflicts } = planGgufDrafts([[weight]], [architecture], remotePaths, selected);
    if (conflicts.length > 0 || add.some(({ path }) => !hasLocal(path))) return true;
    for (const { path } of add) addedDrafts.push(path);
  }
  const conflicts = await findPostDownloadGgufDraftConflicts({
    outputDir,
    selectedTargets,
    selectedArchitectures,
    plannedPaths: [...selected, ...addedDrafts],
    targetGeometry,
  });
  return conflicts.length > 0;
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

const MAX_TEKKEN_JSON_BYTES = 128 * 1024 * 1024;
const MAX_SHARD_INDEX_BYTES = 64 * 1024 * 1024;
const MAX_CONFIG_JSON_BYTES = 16 * 1024 * 1024;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function readBoundedRegularTextSync(filePath: string, maxBytes: number): string | undefined {
  let fd: number | undefined;
  try {
    fd = openSync(filePath, constants.O_RDONLY | constants.O_NONBLOCK);
    const st = fstatSync(fd);
    if (!st.isFile() || st.size <= 0 || st.size > maxBytes) return undefined;
    return readFileSync(fd, 'utf8');
  } catch {
    return undefined;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}

/** Whether `filePath` exists as a directory entry (including dangling symlinks, matching `symlink_metadata`). */
export function isPathOccupiedSync(filePath: string): boolean {
  try {
    lstatSync(filePath);
    return true;
  } catch {
    return false;
  }
}

/** Whether `filePath` resolves to a regular file with at least one byte. */
export function isNonEmptyRegularFile(filePath: string): boolean {
  try {
    const st = statSync(filePath);
    return st.isFile() && st.size > 0;
  } catch {
    return false;
  }
}

function isSafeShardRelPath(relPath: string): boolean {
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

/**
 * Parse a `*.safetensors.index.json` payload and return the sorted unique shard
 * paths declared in `weight_map`, or `null` when malformed, empty, or unsafe.
 */
export function parseSafetensorsIndexShards(raw: string): string[] | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!isPlainObject(parsed) || !isPlainObject(parsed.weight_map)) return null;
  const shards = new Set<string>();
  for (const value of Object.values(parsed.weight_map)) {
    if (typeof value !== 'string' || !isSafeShardRelPath(value)) return null;
    shards.add(value);
  }
  if (shards.size === 0) return null;
  return [...shards].sort();
}

/** Read and parse `indexFileName` under `outputDir`, returning its sorted unique shard paths or `null`. */
export function readSafetensorsIndexShards(outputDir: string, indexFileName: string): string[] | null {
  const raw = readBoundedRegularTextSync(join(outputDir, indexFileName), MAX_SHARD_INDEX_BYTES);
  if (raw === undefined) return null;
  return parseSafetensorsIndexShards(raw);
}

const MAX_REPORTED_MISSING_SPLIT_SHARDS = 8;

function formatSplitShardFileName(
  group: Pick<NemoChonkSplitShardGroup, 'prefix' | 'total' | 'width'>,
  index: number,
): string {
  const idx = String(index).padStart(group.width, '0');
  const total = String(group.total).padStart(group.width, '0');
  return `${group.prefix}-${idx}-of-${total}.safetensors`;
}

/**
 * Validate numbered unindexed safetensors split shard groups
 * (`<prefix>-<idx>-of-<total>.safetensors`) using `model-discovery.ts`'s
 * `collectNemoChonkSplitShardGroups`.
 *
 * Returns missing/unavailable shard filenames (bounded to keep diagnostics
 * concise even for large declared shard counts), or an empty array when there
 * are no numbered shard groups or every shard `1..=total` in every group
 * satisfies `isShardAvailable`.
 */
export function findMissingUnindexedSplitShards(
  candidateFiles: readonly string[],
  isShardAvailable: (shardName: string) => boolean,
): string[] {
  const groups = collectNemoChonkSplitShardGroups(candidateFiles);
  if (groups.length === 0) return [];
  const missing: string[] = [];
  for (const group of groups) {
    if (group.complete) {
      for (const shard of group.files) {
        if (!isShardAvailable(shard)) {
          missing.push(shard);
          if (missing.length >= MAX_REPORTED_MISSING_SPLIT_SHARDS) return missing;
        }
      }
      continue;
    }
    for (let idx = 1; idx <= group.total; idx++) {
      const shard = formatSplitShardFileName(group, idx);
      if (!isShardAvailable(shard)) {
        missing.push(shard);
        if (missing.length >= MAX_REPORTED_MISSING_SPLIT_SHARDS) return missing;
      }
    }
  }
  return missing;
}

const SAFETENSORS_INDEX_PRECEDENCE_FAMILIES = new Set<string>([
  'nemochonk',
  'qwen4_exp',
  'jina_reranker',
  'xlm_roberta_reranker',
]);

/** Whether a parsed `config.json` or `params.json` identifies the Mistral 5 / NemoChonk family. */
export function isNemoChonkConfig(config: unknown): boolean {
  try {
    return matchFamily('<config>', config, { allowNullishDefault: false }) === 'nemochonk';
  } catch {
    return false;
  }
}

/**
 * Whether a parsed `config.json` or `params.json` identifies a family whose
 * native loader resolves `model.safetensors.index.json` before considering a
 * single-file `model.safetensors` / `weights.safetensors`:
 * - `nemochonk` (`models/nemochonk/weights.rs::discover_safetensors_shards`)
 * - `qwen4_exp` (`models/qwen4_exp/weights/mod.rs`)
 * - `jina_reranker` / `xlm_roberta_reranker` (`models/rerank_checkpoint.rs`)
 */
export function hasIndexPrecedenceConfig(config: unknown): boolean {
  try {
    return SAFETENSORS_INDEX_PRECEDENCE_FAMILIES.has(matchFamily('<config>', config, { allowNullishDefault: false }));
  } catch {
    return false;
  }
}

/** Read and parse a JSON object config file under `outputDir`, or `undefined` when missing/invalid. */
export function readJsonConfigObjectSync(outputDir: string, fileName: string): Record<string, unknown> | undefined {
  const raw = readBoundedRegularTextSync(join(outputDir, fileName), MAX_CONFIG_JSON_BYTES);
  if (raw === undefined) return undefined;
  try {
    const parsed: unknown = JSON.parse(raw);
    return isPlainObject(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
}

/** Verify that `<outputDir>/tekken.json` is a non-empty regular file holding a valid JSON object. */
export function isValidTekkenJson(outputDir: string): boolean {
  const raw = readBoundedRegularTextSync(join(outputDir, 'tekken.json'), MAX_TEKKEN_JSON_BYTES);
  if (raw === undefined) return false;
  try {
    return isPlainObject(JSON.parse(raw));
  } catch {
    return false;
  }
}

/**
 * Whether `outputDir` requires a valid `tekken.json` tokenizer: true for any
 * `params.json`-only Mistral-native checkpoint and for any `config.json` (or
 * `params.json`) identifying NemoChonk, while leaving all non-NemoChonk HF
 * families under their existing tokenizer rules.
 */
export function requiresTekkenTokenizer(outputDir: string, fileSet?: ReadonlySet<string>): boolean {
  const hasHfConfig = fileSet ? fileSet.has('config.json') : existsSync(join(outputDir, 'config.json'));
  const hasParams = fileSet ? fileSet.has('params.json') : existsSync(join(outputDir, 'params.json'));
  if (hasHfConfig) {
    const hfConfig = readJsonConfigObjectSync(outputDir, 'config.json');
    if (hfConfig !== undefined && isNemoChonkConfig(hfConfig)) return true;
    if (hasParams) {
      const paramsConfig = readJsonConfigObjectSync(outputDir, 'params.json');
      if (paramsConfig !== undefined && isNemoChonkConfig(paramsConfig)) return true;
    }
    return false;
  }
  return hasParams;
}

/**
 * Whether `outputDir` identifies a checkpoint whose native loader gives
 * `model.safetensors.index.json` precedence over single-file weights
 * (`model.safetensors` / `weights.safetensors`), rather than letting a single
 * weight file override an existing shard index.
 */
export function prefersSafetensorsIndexOverSingleFile(
  outputDir: string,
  fileSet?: ReadonlySet<string>,
  remoteConfig?: unknown,
): boolean {
  const hasHfConfig = fileSet ? fileSet.has('config.json') : existsSync(join(outputDir, 'config.json'));
  const hasParams = fileSet ? fileSet.has('params.json') : existsSync(join(outputDir, 'params.json'));
  if (hasHfConfig) {
    const hfConfig = remoteConfig !== undefined ? remoteConfig : readJsonConfigObjectSync(outputDir, 'config.json');
    if (hfConfig !== undefined && hasIndexPrecedenceConfig(hfConfig)) return true;
    if (hasParams) {
      const paramsConfig = readJsonConfigObjectSync(outputDir, 'params.json');
      if (paramsConfig !== undefined && hasIndexPrecedenceConfig(paramsConfig)) return true;
    }
    return false;
  }
  return hasParams;
}

/** Whether a checkpoint file list carries a recognized model config (`config.json`, or Mistral-native `params.json` + `tekken.json`). */
export function hasModelConfig(files: readonly string[]): boolean {
  return files.includes('config.json') || (files.includes('params.json') && files.includes('tekken.json'));
}

/** Pre-flight check: does `outputDir` already hold a complete model download? */
export function isModelAlreadyDownloaded(
  outputDir: string,
  files: string[],
  excludedPaths: ReadonlySet<string> = new Set(),
): boolean {
  const fileSet = new Set(files.filter((file) => !excludedPaths.has(file)));
  const configFile = fileSet.has('config.json')
    ? 'config.json'
    : fileSet.has('params.json') && fileSet.has('tekken.json')
      ? 'params.json'
      : undefined;
  if (configFile === undefined) return false;
  let parsedConfig: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(readFileSync(join(outputDir, configFile), 'utf8'));
    if (!isPlainObject(parsed)) return false;
    parsedConfig = parsed;
    if (
      configFile === 'params.json' ||
      isNemoChonkConfig(parsedConfig) ||
      (fileSet.has('params.json') && isNemoChonkConfig(readJsonConfigObjectSync(outputDir, 'params.json')))
    ) {
      if (!fileSet.has('tekken.json') || !isValidTekkenJson(outputDir)) return false;
    }
    if (
      parsedConfig.model_type === 'fish_qwen3_omni' &&
      !fileSet.has('codec.safetensors') &&
      !fileSet.has('codec.pth')
    ) {
      return false;
    }
    for (const component of ttsComponents(parsedConfig)) {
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

  // Native Mistral / NemoChonk loaders check `consolidated.safetensors.index.json`
  // before any single file; verify every referenced shard whenever it is present.
  if (fileSet.has('consolidated.safetensors.index.json')) {
    const shards = readSafetensorsIndexShards(outputDir, 'consolidated.safetensors.index.json');
    if (shards === null) return false;
    for (const shard of shards) {
      if (excludedPaths.has(shard) || !isNonEmptyRegularFile(join(outputDir, shard))) return false;
    }
    return true;
  }

  // Families whose loaders resolve `model.safetensors.index.json` before
  // single-file weights (NemoChonk, Qwen4Exp, rerankers) must validate the
  // index whenever present rather than letting `model.safetensors` /
  // `weights.safetensors` mask missing indexed shards.
  const indexTakesPrecedence =
    configFile === 'params.json' ||
    hasIndexPrecedenceConfig(parsedConfig) ||
    (fileSet.has('params.json') && hasIndexPrecedenceConfig(readJsonConfigObjectSync(outputDir, 'params.json')));
  if (indexTakesPrecedence && fileSet.has('model.safetensors.index.json')) {
    const shards = readSafetensorsIndexShards(outputDir, 'model.safetensors.index.json');
    if (shards === null) return false;
    for (const shard of shards) {
      if (excludedPaths.has(shard) || !isNonEmptyRegularFile(join(outputDir, shard))) return false;
    }
    return true;
  }

  const hasSingleModel =
    fileSet.has('model.safetensors') ||
    fileSet.has('weights.safetensors') ||
    (fileSet.has('consolidated.safetensors') && isNonEmptyRegularFile(join(outputDir, 'consolidated.safetensors')));
  const hasPaddleModel = fileSet.has('inference.pdiparams');
  if (hasSingleModel || hasPaddleModel) return true;

  if (!fileSet.has('model.safetensors.index.json')) return false;
  const shards = readSafetensorsIndexShards(outputDir, 'model.safetensors.index.json');
  if (shards === null) return false;
  for (const shard of shards) {
    if (excludedPaths.has(shard) || !isNonEmptyRegularFile(join(outputDir, shard))) return false;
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
