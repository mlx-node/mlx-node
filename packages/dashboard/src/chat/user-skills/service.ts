/**
 * Orchestration service for Portato's skills-only installer (`UserSkillsService`).
 *
 * Coordinates target validation (`checkWorkFolder`), remote policy checks, safe git/local/marketplace staging,
 * 2-step plan preview + TOCTOU-verified atomic install, update checking, dirty-edit guards, atomic removal,
 * and `mlx-agent` inspection & marketplace delegation.
 */

import { randomBytes, randomUUID } from 'node:crypto';
import { type Stats } from 'node:fs';
import { chmod, lstat, mkdir, readdir, readFile, realpath, rename, rm, writeFile } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join } from 'node:path';

import { ApiError } from '../../api/errors.js';
import { below } from '../agent/roots.js';
import type { ChatPaths } from '../paths.js';
import { sha256Hex } from '../skills/manifest.js';
import { checkWorkFolder, cwdError, realFolder, type WorkFolderRules } from '../work-folder.js';
import type { GitDeps } from '../work-git.js';
import { defaultWorkSettings, readWorkSettingsSync, type WorkSettings } from '../work-settings.js';
import {
  checkRemoteHead,
  cloneToStage,
  isGitAvailable,
  makeGitDeps,
  readLocalRepoHeadSha,
  stageGitCommitFromLocalRepo,
  stageLocalFolder,
  stageSkillSourceDir,
  type FetcherDeps,
} from './fetcher.js';
import { SkillsJournal, targetKey, type SkillJournalOp, type SkillTransactionJournal } from './journal.js';
import {
  addMarketplace,
  checkRemotePolicy,
  listMarketplaces,
  readGitOriginUrl,
  readLocalPolicyLayers,
  refreshMarketplace,
  removeMarketplace,
  resolveMarketplacePlugin,
  runInspect,
  summarizeRemotePolicy,
  type AgentCliRunner,
  type AgentResolutionLike,
  type MarketplaceDeps,
  type RemotePolicy,
  type ResolvedMarketplacePlugin,
} from './marketplace.js';
import { normalizeTargetRoot, SkillsRegistry } from './registry.js';
import {
  detectHooksOrMcp,
  discoverSkillsInDir,
  executablesFromFiles,
  hashesEqual,
  isFullCommitSha,
  isGithubUrl,
  isInstallableSkillName,
  isReservedSkillName,
  isSafeFolderName,
  isValidGitRef,
  isValidSkillName,
  listSkillDirFiles,
  lstatOrNull,
  normalizeGitUrlForPolicy,
  normalizeSkillName,
  parseGitSourceInput,
  parseSkillFrontmatter,
  readSkillMarkdownPreview,
  resolveSafeChildDir,
  scanSkillDirectory,
  snapshotInstalledSkillDir,
  snapshotsEqual,
  type ScannedSkill,
  type SkillDirSnapshot,
} from './scanner.js';
import {
  SKILL_REFUSAL_REASONS,
  type CheckUpdatesResponse,
  type MarketplacesResponse,
  type PlannedSkill,
  type PlanSkillRequest,
  type PlanSource,
  type RemoveSkillRequest,
  type RemoveSkillResponse,
  type SkillDetailResponse,
  type SkillInstallRequest,
  type SkillInstallResponse,
  type SkillListItem,
  type SkillOrigin,
  type SkillPlanResponse,
  type SkillProvenance,
  type SkillProvenanceSource,
  type SkillRefusalReason,
  type SkillScope,
  type SkillsListResponse,
  type SkillUpdateCandidate,
  type SkillWarning,
  type UpdateSkillRequest,
  type UpdateSkillResponse,
} from './types.js';

export const DEFAULT_PLAN_TTL_MS = 10 * 60 * 1000;
export const MAX_CONCURRENT_REMOTE_FETCHES = 4;
const MAX_ACTIVE_PLANS = 8;
const MAX_SKILL_PATH_CHARS = 4_096;

export interface UserSkillsServiceOptions {
  paths: ChatPaths;
  agentHome: string;
  homeDir: string;
  baseEnv?: NodeJS.ProcessEnv;
  loginPath?: string | null | Promise<string | null> | (() => Promise<string | null>);
  resolveAgent: () => AgentResolutionLike;
  workFolderRules: WorkFolderRules;
  gitDeps?: Partial<GitDeps>;
  /** Tests only: allow `file://` URLs and git file protocol for local bare git repo fixtures. Default false. */
  allowFileProtocol?: boolean;
  /** Work settings or reader (used for `claudeCode` toggle when running `mlx-agent inspect`). */
  workSettings?: WorkSettings | (() => WorkSettings);
  /** Tests only: override `mlx-agent` CLI invocation. */
  runAgent?: AgentCliRunner;
  now?: () => number;
  platform?: NodeJS.Platform;
  planTtlMs?: number;
  /** Tests only: override pre-checkout git tree byte budget. */
  maxCheckoutBytes?: number;
  /** Tests only: override pre-checkout git tree file-count budget. */
  maxCheckoutFiles?: number;
  /** Tests only: override git transfer byte quota (`stageDir` disk growth during clone/fetch). */
  maxTransferBytes?: number;
  /** Tests only: override transfer watchdog poll interval in ms (default 150ms). */
  transferPollMs?: number;
  /** Tests only: override concurrent remote fetch limit (default 4). */
  maxConcurrentFetches?: number;
  /** Tests only: override system policy directory (default `/etc/grok` on POSIX). */
  systemConfigDir?: string;
  /** Tests only: override Claude `managed-settings.json` path (`null` disables host default fallback). */
  claudeManagedSettingsPath?: string | null;
}

interface ResolvedTarget {
  scope: SkillScope;
  targetRoot: string;
  targetDir: string;
  inspectCwd: string;
  projectRoot?: string;
}

type CachedPlanPolicyCheck =
  | null
  | { kind: 'git'; url: string; requestedRef: string | undefined }
  | { kind: 'marketplace-git'; url: string | null; requestedRef: string | undefined }
  | { kind: 'marketplace-local'; managedSettingsPath?: string };

interface StagedSourceOutcome {
  sourceLabel: string;
  resolvedSha?: string;
  sourceProvenanceBase: SkillProvenanceSource;
  policyCheck: CachedPlanPolicyCheck;
  skills: ScannedSkill[];
  skippedHooksOrMcp: string[];
  warnings: SkillWarning[];
}

interface CachedPlannedSkill {
  scanned: ScannedSkill;
  existedAtPlan: boolean;
  existingSnapshotAtPlan: SkillDirSnapshot | null;
}

interface CachedPlan {
  planId: string;
  createdAt: number;
  expiresAt: number;
  stageDir: string;
  scope: SkillScope;
  targetRoot: string;
  targetDir: string;
  inspectCwd: string;
  projectRoot?: string;
  projectIdentity: string | null;
  sourceLabel: string;
  resolvedSha?: string;
  sourceProvenanceBase: SkillProvenanceSource;
  policyCheck: CachedPlanPolicyCheck;
  skills: Map<string, CachedPlannedSkill>;
  skippedHooksOrMcp: string[];
  warnings: SkillWarning[];
}

function abortedError(message = 'Operation was cancelled.'): ApiError {
  return new ApiError('E_BAD_REQUEST', message, SKILL_REFUSAL_REASONS.aborted);
}

/**
 * Returns a non-symlink directory's unique filesystem identity (`dev:ino`), or `null` if the path
 * is missing, is a symbolic link, or is not a directory.
 */
async function dirIdentity(dirPath: string): Promise<string | null> {
  try {
    const st = await lstat(dirPath, { bigint: true });
    if (st.isSymbolicLink() || !st.isDirectory()) return null;
    return `${st.dev}:${st.ino}`;
  } catch {
    return null;
  }
}

/**
 * Ensures `targetRoot` exists as a non-symlink directory (`0700` when created) and returns its
 * unique filesystem identity (`dev:ino`).
 */
async function ensureTargetRootIdentity(targetRoot: string, recursive: boolean): Promise<string> {
  const existingSt = await lstatOrNull(targetRoot);
  if (existingSt !== null && (existingSt.isSymbolicLink() || !existingSt.isDirectory())) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Target skills root cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }
  if (existingSt === null) {
    try {
      await mkdir(targetRoot, recursive ? { recursive: true, mode: 0o700 } : { mode: 0o700 });
      await chmod(targetRoot, 0o700);
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (!recursive && code === 'ENOENT') {
        throw ApiError.conflict(
          'Project folder is no longer valid. Check the source again.',
          SKILL_REFUSAL_REASONS.conflict,
        );
      }
      if (code !== 'EEXIST') {
        throw error;
      }
    }
  }
  const identity = await dirIdentity(targetRoot);
  if (identity === null) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Target skills root cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }
  return identity;
}

function isDirectChildOf(childPath: string, parentDir: string): boolean {
  if (childPath === '' || childPath.includes('\0')) return false;
  const base = basename(childPath);
  if (base === '' || base === '.' || base === '..') return false;
  return dirname(childPath) === parentDir && join(parentDir, base) === childPath;
}

function isValidQuarantinePath(quarantinePath: string | undefined, targetDir: string): quarantinePath is string {
  return (
    quarantinePath !== undefined &&
    isDirectChildOf(quarantinePath, targetDir) &&
    basename(quarantinePath).startsWith('.rollback-')
  );
}

function repoFallbackNameFromUrl(url: string): string {
  let clean = url.trim();
  while (clean.endsWith('/') && clean.length > 1) clean = clean.slice(0, -1);
  if (clean.endsWith('.git')) clean = clean.slice(0, -4);
  const slash = clean.lastIndexOf('/');
  const colon = clean.lastIndexOf(':');
  const cut = Math.max(slash, colon);
  return cut === -1 ? clean : clean.slice(cut + 1);
}

function provenanceOrigin(source: SkillProvenanceSource): SkillOrigin {
  if (source.kind === 'git') return isGithubUrl(source.url) ? 'github' : 'git';
  if (source.kind === 'marketplace') return 'marketplace';
  return 'local';
}

function isPathInsideDir(candidatePath: string, rootDir: string): boolean {
  const normCandidate = realFolder(candidatePath);
  const normRoot = realFolder(rootDir);
  if (normCandidate === normRoot) return true;
  const prefix = normRoot.endsWith('/') ? normRoot : `${normRoot}/`;
  return normCandidate.startsWith(prefix);
}

function classifyExternalOrigin(skillDir: string, agentHome: string, sourceType: string, vendor?: string): SkillOrigin {
  if (sourceType === 'bundled' || isPathInsideDir(skillDir, join(agentHome, 'bundled'))) return 'bundled';
  if (vendor === 'claude' || skillDir.includes('/.claude/') || skillDir.includes('\\.claude\\')) return 'claude';
  if (vendor === 'cursor' || skillDir.includes('/.cursor/') || skillDir.includes('\\.cursor\\')) return 'cursor';
  if (skillDir.includes('/.agents/') || skillDir.includes('\\.agents\\')) return 'agents';
  if (sourceType === 'plugin') return 'marketplace';
  return 'manual';
}

function buildWarnings(
  skippedHooksOrMcp: readonly string[],
  skills: readonly ScannedSkill[],
  skippedReservedSkills: readonly string[] = [],
): SkillWarning[] {
  const warnings: SkillWarning[] = [];
  if (skippedHooksOrMcp.length > 0) {
    warnings.push({ kind: 'skipped-hooks-or-mcp', skipped: [...skippedHooksOrMcp] });
  }
  if (skippedReservedSkills.length > 0) {
    warnings.push({ kind: 'skipped-reserved-skills', skipped: [...skippedReservedSkills] });
  }
  for (const skill of skills) {
    if (skill.hasScripts && skill.scriptFiles.length > 0) {
      warnings.push({ kind: 'includes-scripts', skill: skill.name, files: [...skill.scriptFiles] });
    }
  }
  return warnings;
}

function resolveSkillNameFromMarkdown(markdown: string, folderName: string): string | null {
  const fm = parseSkillFrontmatter(markdown);
  return (fm.name !== undefined ? normalizeSkillName(fm.name) : null) ?? normalizeSkillName(folderName);
}

/**
 * Verifies `<dirPath>/SKILL.md` is a regular non-symlink file whose resolved frontmatter/folder
 * skill name matches `expectedName`.
 */
async function hasMatchingSkillMd(dirPath: string, folderName: string, expectedName: string): Promise<boolean> {
  let markdown: string;
  try {
    ({ markdown } = await readSkillMarkdownPreview(dirPath));
  } catch {
    return false;
  }
  return resolveSkillNameFromMarkdown(markdown, folderName) === expectedName;
}

/**
 * Verifies that `target.targetRoot` and `target.targetDir` are real directories (never symlinks)
 * and, for project scope, that `target.projectRoot` is a real directory matching `checkWorkFolder`
 * and strictly containing `targetRoot` and `targetDir`.
 */
async function assertSafeTargetDirs(
  target: Pick<ResolvedTarget, 'scope' | 'targetRoot' | 'targetDir' | 'projectRoot'>,
  workFolderRules: WorkFolderRules,
  opts: { requireTargetDir?: boolean } = {},
): Promise<void> {
  let projectReal: string | undefined;
  if (target.scope === 'project') {
    if (target.projectRoot === undefined) {
      throw new ApiError('E_BAD_REQUEST', 'Choose a project folder first.', SKILL_REFUSAL_REASONS.cwdInvalid);
    }
    const projectSt = await lstatOrNull(target.projectRoot);
    if (projectSt === null) {
      throw new ApiError('E_BAD_REQUEST', 'That folder does not exist any more.', SKILL_REFUSAL_REASONS.cwdInvalid);
    }
    if (projectSt.isSymbolicLink()) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Project folder cannot be a symbolic link.',
        SKILL_REFUSAL_REASONS.symlinkBlocked,
      );
    }
    if (!projectSt.isDirectory()) {
      throw new ApiError('E_BAD_REQUEST', 'That is not a folder.', SKILL_REFUSAL_REASONS.cwdInvalid);
    }
    const checked = await checkWorkFolder(target.projectRoot, workFolderRules);
    if (!checked.ok) {
      throw cwdError(checked.problem);
    }
    if (checked.path !== target.projectRoot) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Project folder cannot be a symbolic link.',
        SKILL_REFUSAL_REASONS.symlinkBlocked,
      );
    }
    projectReal = checked.path;
  }

  const rootSt = await lstatOrNull(target.targetRoot);
  if (rootSt !== null && (rootSt.isSymbolicLink() || !rootSt.isDirectory())) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Target skills root cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }
  const dirSt = await lstatOrNull(target.targetDir);
  if (dirSt !== null && (dirSt.isSymbolicLink() || !dirSt.isDirectory())) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Target skills directory cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }
  if (projectReal !== undefined) {
    if (rootSt !== null) {
      let realTargetRoot: string;
      try {
        realTargetRoot = await realpath(target.targetRoot);
      } catch {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Target skills root cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      if (realTargetRoot === projectReal || !below(realTargetRoot, projectReal)) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Target skills root cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
    }
    if (dirSt !== null) {
      let realTargetDir: string;
      try {
        realTargetDir = await realpath(target.targetDir);
      } catch {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Target skills directory cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      if (realTargetDir === projectReal || !below(realTargetDir, projectReal)) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Target skills directory cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
    }
  }
  if (opts.requireTargetDir === true && dirSt === null) {
    throw ApiError.notFound('Target skills directory was not found.');
  }
}

async function isSafeTargetDirs(
  target: Pick<ResolvedTarget, 'scope' | 'targetRoot' | 'targetDir' | 'projectRoot'>,
  workFolderRules: WorkFolderRules,
): Promise<boolean> {
  try {
    await assertSafeTargetDirs(target, workFolderRules);
    return true;
  } catch {
    return false;
  }
}

interface StagedSwap {
  name: string;
  dest: string;
  backupPath: string | null;
  quarantinePath: string;
  expectedSnapshot: SkillDirSnapshot;
}

interface StageAndSwapOptions {
  allowOverwrite: boolean;
  expectedSnapshot: { hashes: Record<string, string>; executables?: readonly string[] } | null;
  tmpPath: string;
  backupPath?: string;
  quarantinePath: string;
  conflictReason?: SkillRefusalReason;
  conflictMessage?: string;
  platform?: NodeJS.Platform;
  /** Re-verifies the parent directory chain (`projectRoot`, `targetRoot`, `targetDir`) before mutating disk. */
  verifyParents?: () => Promise<void>;
}

/**
 * Copies ONLY the verified files of a `ScannedSkill` into a newly created `destDir` (`0700` dirs, `0700`/`0600`
 * files), re-checking non-symlink regular file status, POSIX owner execute bit, and SHA-256 content hashes.
 */
async function copyVerifiedSkillFiles(skill: ScannedSkill, destDir: string, platform: NodeJS.Platform): Promise<void> {
  await mkdir(destDir, { recursive: true, mode: 0o700 });
  await chmod(destDir, 0o700);
  for (const file of skill.files) {
    const segments = file.path.split('/');
    const srcPath = join(skill.sourceDir, ...segments);
    const srcSt = await lstat(srcPath);
    if (srcSt.isSymbolicLink() || !srcSt.isFile()) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Staged skill file is no longer valid.',
        SKILL_REFUSAL_REASONS.symlinkBlocked,
      );
    }
    if (platform !== 'win32') {
      const srcExecutable = (srcSt.mode & 0o100) !== 0;
      if (srcExecutable !== (file.executable === true)) {
        throw new ApiError(
          'E_CONFLICT',
          'Staged files changed before installation. Please inspect again.',
          SKILL_REFUSAL_REASONS.planExpired,
        );
      }
    }
    const data = await readFile(srcPath);
    const expectedHash = skill.hashes[file.path];
    if (expectedHash === undefined || sha256Hex(data) !== expectedHash) {
      throw new ApiError(
        'E_CONFLICT',
        'Staged files changed before installation. Please inspect again.',
        SKILL_REFUSAL_REASONS.planExpired,
      );
    }
    let dir = destDir;
    for (const segment of segments.slice(0, -1)) {
      dir = join(dir, segment);
      await mkdir(dir, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== 'EEXIST') throw error;
      });
      await chmod(dir, 0o700);
    }
    const dstFile = join(dir, segments[segments.length - 1]!);
    const mode = file.executable === true ? 0o700 : 0o600;
    await writeFile(dstFile, data, { mode, flag: 'wx' });
    await chmod(dstFile, mode);
  }
}

/**
 * Phase 1 of two-phase atomic installation: stages into the pre-journaled `tmpPath` (`0700` dirs, `0700`/`0600` files),
 * re-verifies staged hashes and POSIX execute bits, enforces expected destination state right at the swap boundary
 * (including a post-isolation hash check of `backupPath` for overwrites), swaps via `rename`, and returns the swap
 * record WITHOUT deleting `backupPath` yet so callers can roll back if a later skill or registry commit fails.
 */
async function stageAndSwapIn(targetDir: string, skill: ScannedSkill, opts: StageAndSwapOptions): Promise<StagedSwap> {
  const platform = opts.platform ?? process.platform;
  const conflictReason = opts.conflictReason ?? SKILL_REFUSAL_REASONS.conflict;

  await opts.verifyParents?.();

  const targetDirSt = await lstatOrNull(targetDir);
  if (targetDirSt !== null && (targetDirSt.isSymbolicLink() || !targetDirSt.isDirectory())) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Target skills directory cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }
  if (targetDirSt === null) {
    try {
      await mkdir(targetDir, { mode: 0o700 });
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code === 'ENOENT') {
        throw ApiError.conflict(
          'Target skills root changed on disk before swap. Check the source again.',
          SKILL_REFUSAL_REASONS.conflict,
        );
      }
      if (code !== 'EEXIST') throw error;
    }
  }
  await opts.verifyParents?.();
  await chmod(targetDir, 0o700);

  const dest = join(targetDir, skill.name);
  const expectedPostSnapshot: SkillDirSnapshot = {
    hashes: skill.hashes,
    executables: executablesFromFiles(skill.files),
  };
  const existingSt = await lstatOrNull(dest);
  if (existingSt !== null && existingSt.isSymbolicLink()) {
    throw new ApiError(
      'E_BAD_REQUEST',
      `Refusing to overwrite symbolic link at "${skill.name}".`,
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }

  const tmp = opts.tmpPath;
  let tmpCreated = false;
  try {
    await opts.verifyParents?.();
    await mkdir(tmp, { mode: 0o700 });
    tmpCreated = true;
    await copyVerifiedSkillFiles(skill, tmp, platform);

    if (!opts.allowOverwrite) {
      await opts.verifyParents?.();
      const preSwapSt = await lstatOrNull(dest);
      if (preSwapSt !== null) {
        if (preSwapSt.isSymbolicLink()) {
          throw new ApiError(
            'E_BAD_REQUEST',
            `Refusing to overwrite symbolic link at "${skill.name}".`,
            SKILL_REFUSAL_REASONS.symlinkBlocked,
          );
        }
        throw ApiError.conflict(
          opts.conflictMessage ?? `Destination "${skill.name}" appeared after preview. Check the source again.`,
          conflictReason,
        );
      }
      await opts.verifyParents?.();
      try {
        await rename(tmp, dest);
      } catch (renameErr) {
        const code = (renameErr as NodeJS.ErrnoException).code;
        if (code === 'EEXIST' || code === 'ENOTEMPTY' || code === 'EISDIR' || code === 'ENOTDIR' || code === 'EPERM') {
          const postErrSt = await lstatOrNull(dest);
          if (postErrSt !== null && postErrSt.isSymbolicLink()) {
            throw new ApiError(
              'E_BAD_REQUEST',
              `Refusing to overwrite symbolic link at "${skill.name}".`,
              SKILL_REFUSAL_REASONS.symlinkBlocked,
            );
          }
          if (postErrSt !== null) {
            throw ApiError.conflict(
              opts.conflictMessage ?? `Destination "${skill.name}" appeared after preview. Check the source again.`,
              conflictReason,
            );
          }
        }
        throw renameErr;
      }
      return {
        name: skill.name,
        dest,
        backupPath: null,
        quarantinePath: opts.quarantinePath,
        expectedSnapshot: expectedPostSnapshot,
      };
    }

    const backupPath = opts.backupPath;
    if (backupPath === undefined) {
      throw ApiError.internal('Missing backup path for overwrite swap.');
    }

    await opts.verifyParents?.();
    const preSwapSt = await lstatOrNull(dest);
    if (preSwapSt !== null && preSwapSt.isSymbolicLink()) {
      throw new ApiError(
        'E_BAD_REQUEST',
        `Refusing to overwrite symbolic link at "${skill.name}".`,
        SKILL_REFUSAL_REASONS.symlinkBlocked,
      );
    }
    if (preSwapSt === null) {
      throw ApiError.conflict(
        opts.conflictMessage ?? `Existing skill "${skill.name}" changed on disk before swap. Check the source again.`,
        conflictReason,
      );
    }
    if (!preSwapSt.isDirectory()) {
      throw ApiError.conflict(
        opts.conflictMessage ?? `Existing skill "${skill.name}" changed on disk before swap. Check the source again.`,
        conflictReason,
      );
    }

    await opts.verifyParents?.();
    try {
      await rename(dest, backupPath);
    } catch (moveErr) {
      if ((moveErr as NodeJS.ErrnoException).code === 'ENOENT') {
        throw ApiError.conflict(
          opts.conflictMessage ?? `Existing skill "${skill.name}" changed on disk before swap. Check the source again.`,
          conflictReason,
        );
      }
      throw moveErr;
    }

    // Re-snapshot the isolated backup directory so any concurrent content or mode edit to `dest` is detected and preserved.
    const actualBackupSnapshot = await snapshotInstalledSkillDir(backupPath, platform);
    if (
      opts.expectedSnapshot === null ||
      actualBackupSnapshot === null ||
      !snapshotsEqual(actualBackupSnapshot, opts.expectedSnapshot, platform)
    ) {
      let parentsSafe = true;
      if (opts.verifyParents !== undefined) {
        try {
          await opts.verifyParents();
        } catch {
          parentsSafe = false;
        }
      }
      if (parentsSafe) {
        await rename(backupPath, dest).catch(() => {});
      }
      throw ApiError.conflict(
        opts.conflictMessage ?? `Existing skill "${skill.name}" changed on disk before swap. Check the source again.`,
        conflictReason,
      );
    }

    await opts.verifyParents?.();
    try {
      await rename(tmp, dest);
    } catch (renameErr) {
      let parentsSafe = true;
      if (opts.verifyParents !== undefined) {
        try {
          await opts.verifyParents();
        } catch {
          parentsSafe = false;
        }
      }
      if (parentsSafe) {
        await rename(backupPath, dest).catch(() => {});
      }
      const code = (renameErr as NodeJS.ErrnoException).code;
      if (code === 'EEXIST' || code === 'ENOTEMPTY' || code === 'EISDIR' || code === 'ENOTDIR') {
        throw ApiError.conflict(
          opts.conflictMessage ?? `Existing skill "${skill.name}" changed on disk before swap. Check the source again.`,
          conflictReason,
        );
      }
      throw renameErr;
    }
    return {
      name: skill.name,
      dest,
      backupPath,
      quarantinePath: opts.quarantinePath,
      expectedSnapshot: expectedPostSnapshot,
    };
  } catch (error) {
    if (tmpCreated) {
      let parentsSafe = true;
      if (opts.verifyParents !== undefined) {
        try {
          await opts.verifyParents();
        } catch {
          parentsSafe = false;
        }
      }
      if (parentsSafe) {
        await rm(tmp, { recursive: true, force: true }).catch(() => {});
      }
    }
    throw error;
  }
}

/** Phase 2 (commit): removes backup directories once disk swaps and the registry commit have both succeeded. */
async function commitSwaps(swaps: readonly StagedSwap[]): Promise<boolean> {
  let ok = true;
  for (const swap of swaps) {
    if (swap.backupPath !== null) {
      try {
        await rm(swap.backupPath, { recursive: true, force: true });
      } catch {
        ok = false;
      }
    }
  }
  return ok;
}

/**
 * Phase 2 (rollback): atomically quarantines each newly swapped skill directory via its pre-journaled
 * `quarantinePath`, restores the previous backup directory (`backupPath -> dest`) before deleting the
 * quarantine tree, and checks each live destination snapshot first so concurrent post-swap edits
 * (and their backups) are never erased. Returns `true` only when every swap rolled back cleanly.
 */
async function rollbackSwaps(swaps: readonly StagedSwap[], platform: NodeJS.Platform): Promise<boolean> {
  let allClean = true;
  for (let i = swaps.length - 1; i >= 0; i -= 1) {
    const swap = swaps[i]!;
    let destSt: Stats | null = null;
    try {
      destSt = await lstat(swap.dest);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        allClean = false;
        continue;
      }
    }

    if (destSt !== null) {
      if (destSt.isSymbolicLink() || !destSt.isDirectory()) {
        allClean = false;
        continue;
      }
      const liveSnap = await snapshotInstalledSkillDir(swap.dest, platform);
      if (liveSnap === null || !snapshotsEqual(liveSnap, swap.expectedSnapshot, platform)) {
        // Live directory diverged right after the swap; preserve BOTH `swap.dest` and `swap.backupPath`.
        allClean = false;
        continue;
      }
      const qSt = await lstatOrNull(swap.quarantinePath);
      if (qSt !== null) {
        allClean = false;
        continue;
      }
      try {
        await rename(swap.dest, swap.quarantinePath);
      } catch {
        allClean = false;
        continue;
      }
      if (swap.backupPath !== null) {
        const backupSt = await lstatOrNull(swap.backupPath);
        if (backupSt === null || backupSt.isSymbolicLink() || !backupSt.isDirectory()) {
          allClean = false;
        } else {
          try {
            await rename(swap.backupPath, swap.dest);
          } catch {
            allClean = false;
          }
        }
      }
      try {
        await rm(swap.quarantinePath, { recursive: true, force: true });
      } catch {
        allClean = false;
      }
    } else if (swap.backupPath !== null) {
      const backupSt = await lstatOrNull(swap.backupPath);
      if (backupSt === null || backupSt.isSymbolicLink() || !backupSt.isDirectory()) {
        allClean = false;
      } else {
        try {
          await rename(swap.backupPath, swap.dest);
        } catch {
          allClean = false;
        }
      }
    }
  }
  return allClean;
}

interface DiskSkillEntry {
  name: string;
  description: string;
  argumentHint?: string;
  userInvocable: boolean;
  path: string;
  origin: SkillOrigin;
  canRemove: boolean;
}

async function scanSkillsRootOnDisk(
  skillsRoot: string,
  origin: SkillOrigin,
  canRemove: boolean,
): Promise<DiskSkillEntry[]> {
  const rootSt = await lstatOrNull(skillsRoot);
  if (rootSt === null || !rootSt.isDirectory()) return [];
  let names: string[];
  try {
    names = (await readdir(skillsRoot)).sort();
  } catch {
    return [];
  }
  const out: DiskSkillEntry[] = [];
  for (const dirName of names) {
    if (dirName.startsWith('.') || dirName === '') continue;
    const skillDir = join(skillsRoot, dirName);
    const dirSt = await lstatOrNull(skillDir);
    if (dirSt === null || !dirSt.isDirectory()) continue;
    // Skip symbolic links inside managed `.mlx-agent/skills/` when listing removable entries.
    if (canRemove && dirSt.isSymbolicLink()) continue;
    let markdown: string;
    try {
      ({ markdown } = await readSkillMarkdownPreview(skillDir));
    } catch {
      continue;
    }
    const fm = parseSkillFrontmatter(markdown);
    const resolvedName = resolveSkillNameFromMarkdown(markdown, dirName) ?? dirName.toLowerCase();
    out.push({
      name: resolvedName,
      description: fm.description,
      ...(fm.argumentHint === undefined ? {} : { argumentHint: fm.argumentHint }),
      userInvocable: fm.userInvocable,
      path: realFolder(skillDir),
      origin,
      canRemove,
    });
  }
  return out;
}

export class UserSkillsService {
  private readonly paths: ChatPaths;
  private readonly agentHome: string;
  private readonly homeDir: string;
  private readonly baseEnv: NodeJS.ProcessEnv;
  private readonly loginPathInput: UserSkillsServiceOptions['loginPath'];
  private readonly resolveAgent: () => AgentResolutionLike;
  private readonly workFolderRules: WorkFolderRules;
  private readonly gitDeps: GitDeps;
  private readonly allowFileProtocol: boolean;
  private readonly workSettingsInput: UserSkillsServiceOptions['workSettings'];
  private readonly runAgentOverride: AgentCliRunner | undefined;
  private readonly now: () => number;
  private readonly platform: NodeJS.Platform;
  private readonly planTtlMs: number;
  private readonly maxCheckoutBytes: number | undefined;
  private readonly maxCheckoutFiles: number | undefined;
  private readonly maxTransferBytes: number | undefined;
  private readonly transferPollMs: number | undefined;
  private readonly maxConcurrentFetches: number;
  private readonly systemConfigDir: string | undefined;
  private readonly claudeManagedSettingsPath: string | null | undefined;
  private readonly registry: SkillsRegistry;
  private readonly journal: SkillsJournal;
  private readonly plans = new Map<string, CachedPlan>();
  private readonly activeFetchAborts = new Set<AbortController>();
  private readonly activeStageDirs = new Set<string>();
  private readonly inFlightPlans = new Set<Promise<unknown>>();
  private chain: Promise<void> = Promise.resolve();
  private activeMutations = 0;
  private activeRemoteFetches = 0;
  private disposed = false;
  private reapedStartup = false;

  constructor(options: UserSkillsServiceOptions) {
    this.paths = options.paths;
    this.agentHome = options.agentHome;
    this.homeDir = options.homeDir;
    this.baseEnv = options.baseEnv ?? process.env;
    this.loginPathInput = options.loginPath;
    this.resolveAgent = options.resolveAgent;
    this.workFolderRules = options.workFolderRules;
    this.platform = options.platform ?? process.platform;
    this.gitDeps = makeGitDeps(options.gitDeps, this.platform);
    this.allowFileProtocol = options.allowFileProtocol === true;
    this.workSettingsInput = options.workSettings;
    this.runAgentOverride = options.runAgent;
    this.now = options.now ?? Date.now;
    this.planTtlMs = options.planTtlMs ?? DEFAULT_PLAN_TTL_MS;
    this.maxCheckoutBytes = options.maxCheckoutBytes;
    this.maxCheckoutFiles = options.maxCheckoutFiles;
    this.maxTransferBytes = options.maxTransferBytes;
    this.transferPollMs = options.transferPollMs;
    this.maxConcurrentFetches = Math.max(1, options.maxConcurrentFetches ?? MAX_CONCURRENT_REMOTE_FETCHES);
    this.systemConfigDir = options.systemConfigDir;
    this.claudeManagedSettingsPath = options.claudeManagedSettingsPath;
    this.registry = new SkillsRegistry(options.paths.skillsRegistry);
    this.journal = new SkillsJournal(options.paths.skillsJournal);
  }

  private enqueue<T>(fn: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    if (signal?.aborted === true) {
      return Promise.reject(abortedError());
    }
    if (signal === undefined) {
      const run = this.chain.then(fn, fn);
      this.chain = run.then(
        () => undefined,
        () => undefined,
      );
      return run;
    }

    const previous = this.chain;
    let started = false;
    let cancelledWhileQueued = false;
    let resolveCaller!: (value: T | PromiseLike<T>) => void;
    let rejectCaller!: (reason: unknown) => void;
    const callerPromise = new Promise<T>((resolve, reject) => {
      resolveCaller = resolve;
      rejectCaller = reject;
    });

    const onAbort = (): void => {
      if (started || cancelledWhileQueued) return;
      cancelledWhileQueued = true;
      rejectCaller(abortedError());
    };
    signal.addEventListener('abort', onAbort, { once: true });

    const runSlot = async (): Promise<void> => {
      signal.removeEventListener('abort', onAbort);
      if (cancelledWhileQueued) return;
      if (signal.aborted) {
        cancelledWhileQueued = true;
        rejectCaller(abortedError());
        return;
      }
      started = true;
      try {
        const result = await fn();
        resolveCaller(result);
      } catch (error) {
        rejectCaller(error);
      }
    };

    this.chain = previous.then(runSlot, runSlot);
    return callerPromise;
  }

  private createLinkedFetchAbort(signal?: AbortSignal): { controller: AbortController; cleanup: () => void } {
    const controller = new AbortController();
    const onAbort = (): void => {
      controller.abort();
    };
    if (this.disposed || signal?.aborted === true) {
      controller.abort();
    } else if (signal !== undefined) {
      signal.addEventListener('abort', onAbort, { once: true });
    }
    this.activeFetchAborts.add(controller);
    return {
      controller,
      cleanup: () => {
        this.activeFetchAborts.delete(controller);
        signal?.removeEventListener('abort', onAbort);
      },
    };
  }

  private async resolveLoginPath(): Promise<string | null> {
    const input = this.loginPathInput;
    if (input === undefined || input === null) return null;
    if (typeof input === 'string') return input;
    if (typeof input === 'function') return await input();
    return await input;
  }

  private readWorkSettings(): WorkSettings {
    if (this.workSettingsInput === undefined) {
      return readWorkSettingsSync(this.paths.workSettings);
    }
    if (typeof this.workSettingsInput === 'function') {
      try {
        return this.workSettingsInput();
      } catch {
        return defaultWorkSettings();
      }
    }
    return this.workSettingsInput;
  }

  private async withRemoteFetchSlot<T>(fn: () => Promise<T>): Promise<T> {
    if (this.activeRemoteFetches >= this.maxConcurrentFetches) {
      throw ApiError.conflict(
        'Too many remote skill fetches are already in progress. Try again in a moment.',
        SKILL_REFUSAL_REASONS.fetchFailed,
      );
    }
    this.activeRemoteFetches += 1;
    try {
      return await fn();
    } finally {
      this.activeRemoteFetches -= 1;
    }
  }

  private async fetcherDeps(): Promise<FetcherDeps> {
    return {
      baseEnv: this.baseEnv,
      homeDir: this.homeDir,
      loginPath: await this.resolveLoginPath(),
      platform: this.platform,
      gitDeps: this.gitDeps,
      allowFileProtocol: this.allowFileProtocol,
      ...(this.maxCheckoutBytes === undefined ? {} : { maxCheckoutBytes: this.maxCheckoutBytes }),
      ...(this.maxCheckoutFiles === undefined ? {} : { maxCheckoutFiles: this.maxCheckoutFiles }),
      ...(this.maxTransferBytes === undefined ? {} : { maxTransferBytes: this.maxTransferBytes }),
      ...(this.transferPollMs === undefined ? {} : { transferPollMs: this.transferPollMs }),
    };
  }

  private async marketplaceDeps(): Promise<MarketplaceDeps> {
    return {
      agentHome: this.agentHome,
      homeDir: this.homeDir,
      baseEnv: this.baseEnv,
      loginPath: await this.resolveLoginPath(),
      platform: this.platform,
      resolveAgent: this.resolveAgent,
      claudeCode: this.readWorkSettings().claudeCode,
      allowFileProtocol: this.allowFileProtocol,
      ...(this.runAgentOverride === undefined ? {} : { runAgent: this.runAgentOverride }),
      ...(this.systemConfigDir === undefined ? {} : { systemConfigDir: this.systemConfigDir }),
      ...(this.claudeManagedSettingsPath === undefined
        ? {}
        : { claudeManagedSettingsPath: this.claudeManagedSettingsPath }),
    };
  }

  private async resolveTarget(scope: SkillScope, project?: string): Promise<ResolvedTarget> {
    if (scope === 'user') {
      const targetRoot = normalizeTargetRoot(this.agentHome);
      await mkdir(this.paths.workProcess, { recursive: true, mode: 0o700 });
      await chmod(this.paths.workProcess, 0o700);
      return {
        scope: 'user',
        targetRoot,
        targetDir: join(targetRoot, 'skills'),
        inspectCwd: this.paths.workProcess,
      };
    }
    if (project === undefined || project.trim() === '') {
      throw new ApiError('E_BAD_REQUEST', 'Choose a project folder first.', SKILL_REFUSAL_REASONS.cwdInvalid);
    }
    const check = await checkWorkFolder(project, this.workFolderRules);
    if (!check.ok) throw cwdError(check.problem);
    const targetRoot = join(check.path, '.mlx-agent');
    return {
      scope: 'project',
      targetRoot,
      targetDir: join(targetRoot, 'skills'),
      inspectCwd: check.path,
      projectRoot: check.path,
    };
  }

  /**
   * Re-verifies that a project folder still satisfies `checkWorkFolder`, resolves to the exact canonical
   * `projectRoot`, and retains the same non-symlink directory identity (`dev:ino`) captured before preview/fetch.
   */
  private async assertProjectUnchanged(projectRoot: string, expectedIdentity: string | null): Promise<void> {
    const checked = await checkWorkFolder(projectRoot, this.workFolderRules);
    if (!checked.ok) {
      throw ApiError.conflict(
        'Project folder is no longer valid. Check the source again.',
        SKILL_REFUSAL_REASONS.conflict,
      );
    }
    const currentIdentity = await dirIdentity(projectRoot);
    if (
      expectedIdentity === null ||
      currentIdentity === null ||
      currentIdentity !== expectedIdentity ||
      checked.path !== projectRoot
    ) {
      throw ApiError.conflict(
        'Project folder changed after preview. Check the source again.',
        SKILL_REFUSAL_REASONS.conflict,
      );
    }
  }

  /**
   * Re-verifies the entire parent chain (`projectRoot`, `targetRoot`, `targetDir`) and confirms `targetRoot`
   * still holds its captured non-symlink directory identity (`dev:ino`) before mutating or swapping on disk.
   */
  private async verifySwapParents(
    target: Pick<ResolvedTarget, 'scope' | 'targetRoot' | 'targetDir' | 'projectRoot'>,
    projectIdentity: string | null,
    targetRootIdentity: string,
  ): Promise<void> {
    if (target.scope === 'project') {
      if (target.projectRoot === undefined) {
        throw ApiError.conflict(
          'Project folder is no longer valid. Check the source again.',
          SKILL_REFUSAL_REASONS.conflict,
        );
      }
      await this.assertProjectUnchanged(target.projectRoot, projectIdentity);
    }
    await assertSafeTargetDirs(target, this.workFolderRules);
    const currentRootIdentity = await dirIdentity(target.targetRoot);
    if (currentRootIdentity !== targetRootIdentity) {
      const rootSt = await lstatOrNull(target.targetRoot);
      if (rootSt !== null && (rootSt.isSymbolicLink() || !rootSt.isDirectory())) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Target skills root cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      throw ApiError.conflict(
        'Target skills root changed on disk before swap. Check the source again.',
        SKILL_REFUSAL_REASONS.conflict,
      );
    }
  }

  /** Removes leftover staging dirs on disk (startup crash leftovers) and expired in-memory plans. */
  async reapStalePlans(): Promise<void> {
    await this.pruneExpiredPlans();
    const stageSt = await lstatOrNull(this.paths.skillsStage);
    if (stageSt === null || !stageSt.isDirectory()) return;
    const activeNames = new Set<string>([...this.plans.keys(), ...this.activeStageDirs]);
    let entries: string[];
    try {
      entries = await readdir(this.paths.skillsStage);
    } catch {
      return;
    }
    for (const name of entries) {
      if (activeNames.has(name)) continue;
      await rm(join(this.paths.skillsStage, name), { recursive: true, force: true }).catch(() => {});
    }
    this.reapedStartup = true;
  }

  private async ensureStartupReap(): Promise<void> {
    if (this.reapedStartup || this.disposed) return;
    this.reapedStartup = true;
    await this.reapStalePlans().catch(() => {});
    await this.recoverFromJournalIfPresent().catch(() => {});
  }

  /**
   * Lazily recovers an interrupted transaction ONLY when `skills-journal.json` actually exists on disk.
   * When no journal exists, performs zero disk writes and never touches any dot-prefixed folders.
   */
  private async recoverFromJournalIfPresent(): Promise<void> {
    if (this.disposed || this.activeMutations > 0) return;
    if (!(await this.journal.exists())) return;
    await this.enqueue(async () => {
      if (this.disposed) return;
      await this.recoverFromJournalUnlocked();
    });
  }

  /**
   * Recovers interrupted transactions recorded in `skills-journal.json` (must run serialized inside `this.chain`).
   * Iterates over every per-target transaction: removes entries whose recovery completes, keeps entries whose
   * target is currently unavailable (e.g. unmounted external project drive) or whose registry is corrupt, and
   * throws when `opts.requireTargetKey` still has an unresolved transaction (or the journal file itself is corrupt).
   */
  private async recoverFromJournalUnlocked(opts: { requireTargetKey?: string } = {}): Promise<void> {
    const read = await this.journal.readAll();
    if (!read.ok) {
      if (opts.requireTargetKey !== undefined) {
        throw ApiError.internal('Skills transaction journal is corrupt and cannot be recovered automatically.');
      }
      return;
    }
    if (read.transactions.length === 0) return;

    let registryWritable = true;
    try {
      await this.registry.assertWritable();
    } catch {
      registryWritable = false;
    }

    const unresolvedTargetKeys = new Set<string>();

    for (const tx of read.transactions) {
      const txTargetKey = targetKey(tx.scope, tx.targetRoot);
      if (!registryWritable) {
        // Do not destroy backups or discard journal entries when the registry cannot be read cleanly.
        unresolvedTargetKeys.add(txTargetKey);
        continue;
      }

      const resolved = await this.recoverSingleTransaction(tx);
      if (resolved) {
        try {
          await this.journal.remove(tx.txId);
        } catch {
          unresolvedTargetKeys.add(txTargetKey);
        }
      } else {
        unresolvedTargetKeys.add(txTargetKey);
      }
    }

    if (opts.requireTargetKey !== undefined && unresolvedTargetKeys.has(opts.requireTargetKey)) {
      throw ApiError.internal(
        'An interrupted skills transaction for this target could not be recovered automatically.',
      );
    }
  }

  private async recoverSingleTransaction(tx: SkillTransactionJournal): Promise<boolean> {
    const projectRoot = tx.scope === 'project' ? (tx.projectRoot ?? dirname(tx.targetRoot)) : undefined;
    const layoutValid =
      tx.scope === 'user'
        ? normalizeTargetRoot(tx.targetRoot) === normalizeTargetRoot(this.agentHome) &&
          dirname(tx.targetDir) === tx.targetRoot &&
          basename(tx.targetDir) === 'skills'
        : basename(tx.targetRoot) === '.mlx-agent' &&
          dirname(tx.targetDir) === tx.targetRoot &&
          basename(tx.targetDir) === 'skills' &&
          (tx.projectRoot === undefined || dirname(tx.targetRoot) === tx.projectRoot);
    if (!layoutValid) {
      return false;
    }

    const targetSafe = await isSafeTargetDirs(
      {
        scope: tx.scope,
        targetRoot: tx.targetRoot,
        targetDir: tx.targetDir,
        ...(projectRoot === undefined ? {} : { projectRoot }),
      },
      this.workFolderRules,
    );
    if (!targetSafe) {
      return false;
    }

    // Verify captured directory identities BEFORE treating missing `targetDir` as resolved or touching any files
    // under `tx.targetDir`, so a different project/root mounted at the same path can never discard or alter `tx`.
    if (tx.projectIdentity !== undefined) {
      if (tx.projectRoot === undefined || (await dirIdentity(tx.projectRoot)) !== tx.projectIdentity) {
        return false;
      }
    }
    if (tx.targetRootIdentity !== undefined) {
      if ((await dirIdentity(tx.targetRoot)) !== tx.targetRootIdentity) {
        return false;
      }
    }

    let targetRootSt: Stats | null = null;
    try {
      targetRootSt = await lstat(tx.targetRoot);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        return false;
      }
    }
    if (targetRootSt !== null && (targetRootSt.isSymbolicLink() || !targetRootSt.isDirectory())) {
      return false;
    }

    let targetDirSt: Stats | null = null;
    try {
      targetDirSt = await lstat(tx.targetDir);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        return false;
      }
    }
    if (targetDirSt === null) {
      // Fresh install that crashed before creating `skills/` needs no disk cleanup.
      if (tx.ops.every((op) => !op.existedBefore)) {
        return true;
      }
      // If `targetRoot` (`.mlx-agent`) itself is missing while pre-existing skills were recorded, keep entry
      // in case the project mount point is currently unmounted; otherwise `skills/` is gone and nothing remains.
      return targetRootSt !== null;
    }
    if (targetDirSt.isSymbolicLink() || !targetDirSt.isDirectory()) {
      return false;
    }

    let allResolved = true;

    // 1. Remove any recorded temporary staging dirs created for this transaction (non-symlink only).
    for (const op of tx.ops) {
      if (
        op.tmpPath !== undefined &&
        isDirectChildOf(op.tmpPath, tx.targetDir) &&
        basename(op.tmpPath).startsWith('.tmp-')
      ) {
        let tmpSt: Stats | null = null;
        try {
          tmpSt = await lstat(op.tmpPath);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
            allResolved = false;
            continue;
          }
        }
        if (tmpSt !== null && !tmpSt.isSymbolicLink() && tmpSt.isDirectory()) {
          try {
            await rm(op.tmpPath, { recursive: true, force: true });
          } catch {
            allResolved = false;
          }
        }
      }
    }

    if (tx.kind === 'remove') {
      for (const op of tx.ops) {
        if (!isDirectChildOf(op.dest, tx.targetDir) || !isSafeFolderName(basename(op.dest))) {
          allResolved = false;
          continue;
        }
        if (
          op.backupPath === undefined ||
          !isDirectChildOf(op.backupPath, tx.targetDir) ||
          (!basename(op.backupPath).startsWith('.deleting-') && !basename(op.backupPath).startsWith('.old-'))
        ) {
          continue;
        }
        let backupSt: Stats | null = null;
        try {
          backupSt = await lstat(op.backupPath);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
            allResolved = false;
          }
          continue;
        }
        if (backupSt.isSymbolicLink() || !backupSt.isDirectory()) {
          continue;
        }
        let destSt: Stats | null = null;
        try {
          destSt = await lstat(op.dest);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
            allResolved = false;
            continue;
          }
        }
        const prov = basename(op.dest) === op.name ? await this.registry.find(tx.scope, tx.targetRoot, op.name) : null;
        const removalCommitted = tx.committed === true || (op.wasManaged === true && prov === null);

        if (removalCommitted) {
          // Removal was committed before recursive deletion began: NEVER restore `op.backupPath`.
          try {
            await rm(op.backupPath, { recursive: true, force: true });
          } catch {
            allResolved = false;
          }
        } else if (destSt === null) {
          // Crash happened before commit marker / before deletion began: restore `op.backupPath` -> `op.dest`.
          try {
            await rename(op.backupPath, op.dest);
          } catch {
            allResolved = false;
          }
        } else {
          // Both `op.dest` and `op.backupPath` exist on an uncommitted removal: NEVER delete `op.backupPath`
          // (it may hold user edits from before the interrupted removal even if `op.dest` matches `prov.files`).
          // Preserve both directories and keep the journal pending so the conflict is surfaced.
          allResolved = false;
        }
      }
      return allResolved;
    }

    // `tx.kind === 'install' || tx.kind === 'update'`
    // Determine `committed` SOLELY from the atomic registry commit (`lastTxId === tx.txId`, or legacy hash match
    // when a legacy registry entry lacks `lastTxId`). NEVER require `dest` on disk to match `expectedPostHashes`
    // for a committed update so post-commit user edits in `dest` are always preserved!
    let transactionCommitted = tx.ops.length > 0;
    for (const op of tx.ops) {
      if (!isDirectChildOf(op.dest, tx.targetDir) || !isSafeFolderName(basename(op.dest))) {
        transactionCommitted = false;
        allResolved = false;
        continue;
      }
      const prov = await this.registry.find(tx.scope, tx.targetRoot, op.name);
      const provMatches =
        prov !== null &&
        (prov.lastTxId !== undefined
          ? prov.lastTxId === tx.txId
          : op.expectedPostHashes !== undefined && hashesEqual(prov.files, op.expectedPostHashes));
      if (!provMatches) {
        transactionCommitted = false;
      }
    }

    if (transactionCommitted) {
      // Committed in registry: NEVER touch or delete `op.dest`. Remove ONLY lingering non-symlink `.old-*` backups.
      for (const op of tx.ops) {
        if (
          op.backupPath !== undefined &&
          isDirectChildOf(op.backupPath, tx.targetDir) &&
          basename(op.backupPath).startsWith('.old-')
        ) {
          let backupSt: Stats | null = null;
          try {
            backupSt = await lstat(op.backupPath);
          } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
              allResolved = false;
            }
            continue;
          }
          if (!backupSt.isSymbolicLink() && backupSt.isDirectory()) {
            try {
              await rm(op.backupPath, { recursive: true, force: true });
            } catch {
              allResolved = false;
            }
          }
        }
      }
      return allResolved;
    }

    // Not committed in registry: roll back every recorded op in reverse order while preserving diverged live dirs.
    for (let i = tx.ops.length - 1; i >= 0; i -= 1) {
      const op = tx.ops[i]!;
      if (!isDirectChildOf(op.dest, tx.targetDir) || !isSafeFolderName(basename(op.dest))) {
        allResolved = false;
        continue;
      }

      // First: finish deleting any recorded quarantine directory from an interrupted rollback (non-symlink only).
      // Quarantine deletion is always independently retryable and never touches `op.dest`.
      const validQuarantinePath = isValidQuarantinePath(op.quarantinePath, tx.targetDir)
        ? op.quarantinePath
        : undefined;
      let quarantineOccupied = false;
      if (validQuarantinePath !== undefined) {
        let qSt: Stats | null = null;
        try {
          qSt = await lstat(validQuarantinePath);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
            allResolved = false;
            quarantineOccupied = true;
          }
        }
        if (qSt !== null) {
          if (!qSt.isSymbolicLink() && qSt.isDirectory()) {
            try {
              await rm(validQuarantinePath, { recursive: true, force: true });
            } catch {
              allResolved = false;
              quarantineOccupied = true;
            }
          } else {
            allResolved = false;
            quarantineOccupied = true;
          }
        }
      }

      let destSt: Stats | null = null;
      try {
        destSt = await lstat(op.dest);
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
          allResolved = false;
          continue;
        }
      }

      let destMatchesExpectedPost = false;
      if (destSt !== null && !destSt.isSymbolicLink() && destSt.isDirectory() && op.expectedPostHashes !== undefined) {
        const destSnapshot = await snapshotInstalledSkillDir(op.dest, this.platform);
        destMatchesExpectedPost =
          destSnapshot !== null &&
          snapshotsEqual(
            destSnapshot,
            {
              hashes: op.expectedPostHashes,
              ...(op.expectedPostExecutables === undefined ? {} : { executables: op.expectedPostExecutables }),
            },
            this.platform,
          );
      }

      if (op.existedBefore) {
        if (
          op.backupPath === undefined ||
          !isDirectChildOf(op.backupPath, tx.targetDir) ||
          !basename(op.backupPath).startsWith('.old-')
        ) {
          continue;
        }
        let backupSt: Stats | null = null;
        try {
          backupSt = await lstat(op.backupPath);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
            allResolved = false;
          }
          continue;
        }
        if (backupSt.isSymbolicLink() || !backupSt.isDirectory()) {
          continue;
        }
        if (destSt === null) {
          try {
            await rename(op.backupPath, op.dest);
          } catch {
            allResolved = false;
          }
        } else if (destMatchesExpectedPost) {
          if (quarantineOccupied) {
            allResolved = false;
            continue;
          }
          const qPath =
            validQuarantinePath ?? join(tx.targetDir, `.rollback-${op.name}-${randomBytes(6).toString('hex')}`);
          try {
            await rename(op.dest, qPath);
          } catch {
            allResolved = false;
            continue;
          }
          try {
            await rename(op.backupPath, op.dest);
          } catch {
            allResolved = false;
          }
          try {
            await rm(qPath, { recursive: true, force: true });
          } catch {
            allResolved = false;
          }
        } else {
          // Live `op.dest` diverged from `expectedPostHashes` (or is a symlink/non-dir): leave `op.dest` untouched
          // so user edits are never lost, and keep the backup + journal entry unresolved.
          allResolved = false;
        }
      } else if (destSt !== null && destMatchesExpectedPost) {
        // Fresh install interrupted before registry commit: atomically quarantine, then delete.
        if (quarantineOccupied) {
          allResolved = false;
          continue;
        }
        const qPath =
          validQuarantinePath ?? join(tx.targetDir, `.rollback-${op.name}-${randomBytes(6).toString('hex')}`);
        try {
          await rename(op.dest, qPath);
        } catch {
          allResolved = false;
          continue;
        }
        try {
          await rm(qPath, { recursive: true, force: true });
        } catch {
          allResolved = false;
        }
      }
    }

    return allResolved;
  }

  private async pruneExpiredPlans(): Promise<void> {
    const now = this.now();
    const expired: CachedPlan[] = [];
    for (const [id, plan] of this.plans) {
      if (now > plan.expiresAt) {
        this.plans.delete(id);
        expired.push(plan);
      }
    }
    for (const plan of expired) {
      await rm(plan.stageDir, { recursive: true, force: true }).catch(() => {});
    }
  }

  private async loadRemotePolicy(inspectCwd: string, signal?: AbortSignal): Promise<RemotePolicy> {
    if (signal?.aborted) {
      throw new ApiError('E_BAD_REQUEST', 'Operation was cancelled.', SKILL_REFUSAL_REASONS.aborted);
    }
    const mDeps = await this.marketplaceDeps();
    const inspect = await runInspect(inspectCwd, mDeps, signal);
    if (signal?.aborted) {
      throw new ApiError('E_BAD_REQUEST', 'Operation was cancelled.', SKILL_REFUSAL_REASONS.aborted);
    }
    if (inspect === null) {
      throw new ApiError(
        'E_UNAVAILABLE',
        'Could not verify marketplace policy from mlx-agent. Local folder installs are still available.',
        SKILL_REFUSAL_REASONS.policyBlocked,
      );
    }
    const localLayers = await readLocalPolicyLayers(
      mDeps,
      inspect.permissions.managedSettingsPath === undefined
        ? {}
        : { managedSettingsPath: inspect.permissions.managedSettingsPath },
    );
    if (signal?.aborted) {
      throw new ApiError('E_BAD_REQUEST', 'Operation was cancelled.', SKILL_REFUSAL_REASONS.aborted);
    }
    const lockdownSources = [
      ...new Set([...inspect.permissions.marketplaceLockdownSources, ...localLayers.lockdownSources]),
    ];
    return {
      lockdownSources,
      allowlist: inspect.permissions.marketplaceAllowlist,
      allowlistLayers: localLayers.allowlistLayers,
      requireSha: localLayers.requireSha || inspect.requireSha,
    };
  }

  private async loadLocalMarketplacePolicy(
    inspectCwd: string,
    signal?: AbortSignal,
    mDepsInput?: MarketplaceDeps,
    fallbackManagedSettingsPath?: string,
  ): Promise<{ policy: RemotePolicy; managedSettingsPath?: string }> {
    if (signal?.aborted) {
      throw abortedError();
    }
    const mDeps = mDepsInput ?? (await this.marketplaceDeps());
    if (signal?.aborted) {
      throw abortedError();
    }
    const localInspect = await runInspect(inspectCwd, mDeps, signal);
    if (signal?.aborted) {
      throw abortedError();
    }
    const managedSettingsPath = localInspect?.permissions.managedSettingsPath ?? fallbackManagedSettingsPath;
    const localPolicyLayers = await readLocalPolicyLayers(
      mDeps,
      managedSettingsPath === undefined ? {} : { managedSettingsPath },
    );
    if (signal?.aborted) {
      throw abortedError();
    }
    const lockdownSources = [
      ...new Set([
        ...(localInspect?.permissions.marketplaceLockdownSources ?? []),
        ...localPolicyLayers.lockdownSources,
      ]),
    ];
    return {
      policy: {
        lockdownSources,
        allowlist: localInspect?.permissions.marketplaceAllowlist ?? [],
        allowlistLayers: localPolicyLayers.allowlistLayers,
        requireSha: false,
      },
      ...(managedSettingsPath === undefined ? {} : { managedSettingsPath }),
    };
  }

  /** Lists skills for User or Project scope, merging `mlx-agent inspect --json`, disk scan, and registry provenance. */
  async list(scope: SkillScope, projectPath?: string, signal?: AbortSignal): Promise<SkillsListResponse> {
    await this.ensureStartupReap();
    await this.recoverFromJournalIfPresent().catch(() => {});
    const target = await this.resolveTarget(scope, projectPath);
    const [fDeps, mDeps, targetDirsSafe] = await Promise.all([
      this.fetcherDeps(),
      this.marketplaceDeps(),
      isSafeTargetDirs(target, this.workFolderRules),
    ]);
    const claudeCode = mDeps.claudeCode;

    const [gitAvailable, inspect, registryEntries] = await Promise.all([
      isGitAvailable(fDeps),
      runInspect(target.inspectCwd, mDeps, signal),
      this.registry.forTarget(scope, target.targetRoot),
    ]);
    const localLayers = await readLocalPolicyLayers(
      mDeps,
      inspect?.permissions.managedSettingsPath === undefined
        ? {}
        : { managedSettingsPath: inspect.permissions.managedSettingsPath },
    );

    const registryByName = new Map<string, SkillProvenance>();
    for (const entry of registryEntries) {
      registryByName.set(entry.name, entry);
    }

    const normTargetDir = targetDirsSafe ? realFolder(target.targetDir) : null;
    const bySkillDir = new Map<string, SkillListItem>();

    // Helper to enrich a targetDir skill with provenance + dirty-edit check.
    const buildItem = async (input: {
      name: string;
      description: string;
      skillDir: string;
      userInvocable: boolean;
      argumentHint?: string;
      disabled: boolean;
      shadowedBy?: string;
      invocableAs?: string;
      fallbackOrigin: SkillOrigin;
    }): Promise<SkillListItem> => {
      const normDir = realFolder(input.skillDir);
      const dirSt = await lstatOrNull(normDir);
      const isInTargetDir =
        targetDirsSafe &&
        normTargetDir !== null &&
        dirname(normDir) === normTargetDir &&
        dirSt !== null &&
        !dirSt.isSymbolicLink() &&
        dirSt.isDirectory();
      const folderName = basename(normDir);
      const dirName = isInTargetDir && isSafeFolderName(folderName) ? folderName : undefined;
      const prov = isInTargetDir ? registryByName.get(folderName) : undefined;
      const managed = prov !== undefined;
      const canRemove = isInTargetDir && dirName !== undefined;
      const origin: SkillOrigin = managed
        ? provenanceOrigin(prov.source)
        : isInTargetDir
          ? 'manual'
          : input.fallbackOrigin;
      let modifiedLocally = false;
      if (managed) {
        const currentSnapshot = await snapshotInstalledSkillDir(normDir, this.platform);
        modifiedLocally =
          currentSnapshot === null ||
          !snapshotsEqual(
            currentSnapshot,
            { hashes: prov.files, ...(prov.executables === undefined ? {} : { executables: prov.executables }) },
            this.platform,
          );
      }
      return {
        name: input.name,
        ...(dirName === undefined ? {} : { dirName }),
        description: input.description,
        scope,
        origin,
        path: normDir,
        managed,
        canRemove,
        modifiedLocally,
        userInvocable: input.userInvocable,
        ...(input.argumentHint === undefined ? {} : { argumentHint: input.argumentHint }),
        disabled: input.disabled,
        ...(input.shadowedBy === undefined ? {} : { shadowedBy: input.shadowedBy }),
        ...(input.invocableAs === undefined ? {} : { invocableAs: input.invocableAs }),
        ...(prov === undefined ? {} : { provenance: prov }),
      };
    };

    // 1. Ingest skills reported by `mlx-agent inspect --json` for the requested scope.
    if (inspect !== null) {
      for (const s of inspect.skills) {
        const skillDir = basename(s.sourcePath) === 'SKILL.md' ? dirname(s.sourcePath) : s.sourcePath;
        if (!targetDirsSafe && below(skillDir, target.targetRoot)) continue;
        if (scope === 'user') {
          if (s.sourceType === 'project') continue;
        } else {
          if (s.sourceType !== 'project') continue;
          if (target.projectRoot !== undefined && !isPathInsideDir(skillDir, target.projectRoot)) continue;
        }
        const normDir = realFolder(skillDir);
        if (bySkillDir.has(normDir)) continue;
        const fallbackOrigin = classifyExternalOrigin(normDir, this.agentHome, s.sourceType, s.vendor);
        // Enrich argumentHint from SKILL.md frontmatter (bounded to 64 KiB) if available.
        let argumentHint: string | undefined;
        try {
          const { markdown } = await readSkillMarkdownPreview(normDir);
          argumentHint = parseSkillFrontmatter(markdown).argumentHint;
        } catch {
          // Optional hint.
        }
        bySkillDir.set(
          normDir,
          await buildItem({
            name: s.name,
            description: s.description,
            skillDir: normDir,
            userInvocable: s.userInvocable,
            ...(argumentHint === undefined ? {} : { argumentHint }),
            disabled: s.disabled,
            ...(s.shadowedBy === undefined ? {} : { shadowedBy: s.shadowedBy }),
            ...(s.invocableAs === undefined ? {} : { invocableAs: s.invocableAs }),
            fallbackOrigin,
          }),
        );
      }
    }

    // 2. Scan the target `.mlx-agent/skills/` folder on disk ONLY when targetRoot and targetDir are verified safe.
    const diskRoots: Array<{ dir: string; origin: SkillOrigin; canRemove: boolean }> = targetDirsSafe
      ? [{ dir: target.targetDir, origin: 'manual', canRemove: true }]
      : [];
    // When `inspect` is unavailable or project is untrusted, also scan standard compat roots so the UI still lists them.
    const needCompatFallback = inspect === null || (scope === 'project' && inspect.projectTrusted === false);
    if (needCompatFallback) {
      if (scope === 'user') {
        diskRoots.push({ dir: join(this.homeDir, '.agents', 'skills'), origin: 'agents', canRemove: false });
        if (claudeCode) {
          diskRoots.push({ dir: join(this.homeDir, '.claude', 'skills'), origin: 'claude', canRemove: false });
        }
        diskRoots.push({ dir: join(this.homeDir, '.cursor', 'skills'), origin: 'cursor', canRemove: false });
        if (targetDirsSafe) {
          diskRoots.push({ dir: join(target.targetRoot, 'bundled', 'skills'), origin: 'bundled', canRemove: false });
        }
      } else if (target.projectRoot !== undefined) {
        diskRoots.push({ dir: join(target.projectRoot, '.agents', 'skills'), origin: 'agents', canRemove: false });
        if (claudeCode) {
          diskRoots.push({ dir: join(target.projectRoot, '.claude', 'skills'), origin: 'claude', canRemove: false });
        }
        diskRoots.push({ dir: join(target.projectRoot, '.cursor', 'skills'), origin: 'cursor', canRemove: false });
      }
    }

    for (const root of diskRoots) {
      const found = await scanSkillsRootOnDisk(root.dir, root.origin, root.canRemove);
      for (const entry of found) {
        if (bySkillDir.has(entry.path)) continue;
        bySkillDir.set(
          entry.path,
          await buildItem({
            name: entry.name,
            description: entry.description,
            skillDir: entry.path,
            userInvocable: entry.userInvocable,
            ...(entry.argumentHint === undefined ? {} : { argumentHint: entry.argumentHint }),
            disabled: false,
            fallbackOrigin: entry.origin,
          }),
        );
      }
    }

    const skills = [...bySkillDir.values()].sort((a, b) => {
      if (a.name !== b.name) return a.name < b.name ? -1 : 1;
      if (a.managed !== b.managed) return a.managed ? -1 : 1;
      return a.path < b.path ? -1 : a.path > b.path ? 1 : 0;
    });

    const effectivePolicy = summarizeRemotePolicy({
      lockdownSources: [
        ...new Set([...(inspect?.permissions.marketplaceLockdownSources ?? []), ...localLayers.lockdownSources]),
      ],
      allowlist: inspect?.permissions.marketplaceAllowlist ?? [],
      allowlistLayers: localLayers.allowlistLayers,
      requireSha: localLayers.requireSha || inspect?.requireSha === true,
    });

    return {
      scope,
      targetDir: target.targetDir,
      projectTrusted: scope === 'project' ? (inspect?.projectTrusted ?? null) : null,
      gitAvailable,
      agentAvailable: inspect !== null,
      canReveal: false,
      policy: effectivePolicy,
      skills,
    };
  }

  /** Returns full detail (capped `SKILL.md` preview, file list with `isScript`, provenance) for a single skill. */
  async detail(
    scope: SkillScope,
    projectPath: string | undefined,
    name: string,
    dirName?: string,
    signal?: AbortSignal,
    skillPath?: string,
  ): Promise<SkillDetailResponse> {
    await this.ensureStartupReap();
    await this.recoverFromJournalIfPresent().catch(() => {});
    const trimmed = name.trim();
    if (trimmed === '' || trimmed.includes('/') || trimmed.includes('\\') || trimmed === '.' || trimmed === '..') {
      throw new ApiError('E_BAD_REQUEST', 'Invalid skill name.', SKILL_REFUSAL_REASONS.invalidSkill);
    }
    if (
      skillPath !== undefined &&
      (skillPath.trim() === '' ||
        skillPath.length > MAX_SKILL_PATH_CHARS ||
        skillPath.includes('\0') ||
        !isAbsolute(skillPath))
    ) {
      throw new ApiError('E_BAD_REQUEST', 'Invalid skill path.', SKILL_REFUSAL_REASONS.invalidSkill);
    }
    const target = await this.resolveTarget(scope, projectPath);

    if (dirName !== undefined) {
      if (!isSafeFolderName(dirName)) {
        throw new ApiError('E_BAD_REQUEST', 'Invalid skill folder name.', SKILL_REFUSAL_REASONS.invalidSkill);
      }
      await assertSafeTargetDirs(target, this.workFolderRules);
      const targetPath = join(target.targetDir, dirName);
      if (dirname(targetPath) !== target.targetDir || basename(targetPath) !== dirName) {
        throw new ApiError('E_BAD_REQUEST', 'Invalid skill folder name.', SKILL_REFUSAL_REASONS.invalidSkill);
      }
      const dirSt = await lstatOrNull(targetPath);
      if (dirSt === null) {
        throw ApiError.notFound(`Skill "${trimmed}" was not found.`);
      }
      if (dirSt.isSymbolicLink() || !dirSt.isDirectory()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Skill directory cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      const skillMdPath = join(targetPath, 'SKILL.md');
      const mdSt = await lstatOrNull(skillMdPath);
      if (mdSt === null) {
        throw ApiError.notFound(`Skill "${trimmed}" was not found.`);
      }
      if (mdSt.isSymbolicLink() || !mdSt.isFile()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'SKILL.md cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      const { markdown, truncated } = await readSkillMarkdownPreview(targetPath);
      const resolvedName = resolveSkillNameFromMarkdown(markdown, dirName) ?? dirName.toLowerCase();
      if (resolvedName !== trimmed) {
        throw ApiError.notFound(`Skill "${trimmed}" was not found in "${dirName}".`);
      }

      const [listed, files] = await Promise.all([
        this.list(scope, projectPath, signal),
        listSkillDirFiles(targetPath, this.platform),
      ]);
      const normTargetPath = realFolder(targetPath);
      if (skillPath !== undefined && normTargetPath !== skillPath) {
        throw ApiError.notFound(`Skill "${trimmed}" was not found.`);
      }
      const skill =
        listed.skills.find((s) => s.dirName === dirName && s.name === trimmed) ??
        listed.skills.find((s) => s.path === normTargetPath);
      if (skill === undefined) {
        throw ApiError.notFound(`Skill "${trimmed}" was not found.`);
      }
      return {
        skill,
        markdown,
        truncated,
        files,
        provenance: skill.provenance ?? null,
        canReveal: false,
      };
    }

    const listed = await this.list(scope, projectPath, signal);
    const matching = listed.skills.filter((s) => s.name === trimmed);
    const skill =
      skillPath !== undefined
        ? matching.find((s) => s.path === skillPath)
        : (matching.find((s) => s.canRemove && s.dirName === trimmed) ??
          matching.find((s) => s.canRemove) ??
          matching[0]);
    if (skill === undefined) {
      throw ApiError.notFound(`Skill "${trimmed}" was not found.`);
    }
    if (skill.canRemove || skill.dirName !== undefined) {
      await assertSafeTargetDirs(target, this.workFolderRules);
      const dirSt = await lstatOrNull(skill.path);
      if (dirSt === null || dirSt.isSymbolicLink() || !dirSt.isDirectory()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Skill directory cannot be a symbolic link.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
    }
    const [{ markdown, truncated }, files] = await Promise.all([
      readSkillMarkdownPreview(skill.path),
      listSkillDirFiles(skill.path, this.platform),
    ]);
    return {
      skill,
      markdown,
      truncated,
      files,
      provenance: skill.provenance ?? null,
      canReveal: false,
    };
  }

  private matchesMarketplaceIdentity(
    expected: Extract<SkillProvenanceSource, { kind: 'marketplace' }>,
    resolved: ResolvedMarketplacePlugin,
  ): boolean {
    const { sourceInfo, entry } = resolved;
    if (entry.sourceKind === 'unsupported') return false;

    if (expected.marketplaceUrl !== undefined) {
      if (
        sourceInfo.kind !== 'git' ||
        sourceInfo.url === undefined ||
        normalizeGitUrlForPolicy(sourceInfo.url) !== normalizeGitUrlForPolicy(expected.marketplaceUrl)
      ) {
        return false;
      }
    }
    if (expected.marketplacePath !== undefined) {
      if (
        sourceInfo.kind !== 'local' ||
        sourceInfo.path === undefined ||
        realFolder(sourceInfo.path) !== realFolder(expected.marketplacePath)
      ) {
        return false;
      }
    }
    if (expected.sourceKind !== undefined && entry.sourceKind !== expected.sourceKind) {
      return false;
    }

    if (entry.sourceKind === 'external-git') {
      if (entry.sourceUrl === undefined || expected.sourceUrl === undefined) return false;
      const parsed = parseGitSourceInput(entry.sourceUrl, { allowFileProtocol: this.allowFileProtocol });
      if (!parsed.ok) return false;
      if (normalizeGitUrlForPolicy(parsed.value.url) !== normalizeGitUrlForPolicy(expected.sourceUrl)) {
        return false;
      }
      const actualSubdir = entry.sourceSubdir ?? parsed.value.subdir ?? '';
      return actualSubdir === (expected.subdir ?? '');
    }

    // `entry.sourceKind === 'local'`
    if (expected.sourceUrl !== undefined) {
      if (
        sourceInfo.kind !== 'git' ||
        sourceInfo.url === undefined ||
        normalizeGitUrlForPolicy(sourceInfo.url) !== normalizeGitUrlForPolicy(expected.sourceUrl)
      ) {
        return false;
      }
    } else if (sourceInfo.kind === 'git') {
      return false;
    }
    return (entry.sourceSubdir ?? '') === (expected.subdir ?? '');
  }

  private async stageAndScanSource(
    source: PlanSource,
    inspectCwd: string,
    stageDir: string,
    signal?: AbortSignal,
    expectedMarketplaceSource?: Extract<SkillProvenanceSource, { kind: 'marketplace' }>,
  ): Promise<StagedSourceOutcome> {
    const [fDeps, mDeps] = await Promise.all([this.fetcherDeps(), this.marketplaceDeps()]);

    if (source.kind === 'git') {
      const parsed = parseGitSourceInput(source.input, { allowFileProtocol: this.allowFileProtocol });
      if (!parsed.ok) {
        throw new ApiError('E_BAD_REQUEST', parsed.message, SKILL_REFUSAL_REASONS.invalidSource);
      }
      return await this.withRemoteFetchSlot(async () => {
        const policy = await this.loadRemotePolicy(inspectCwd, signal);
        checkRemotePolicy(policy, parsed.value.url, parsed.value.ref);

        const repoStage = join(stageDir, 'repo');
        const { repoDir, sha } = await cloneToStage({
          url: parsed.value.url,
          ...(parsed.value.ref === undefined ? {} : { ref: parsed.value.ref }),
          ...(parsed.value.subdir === undefined ? {} : { subdir: parsed.value.subdir }),
          stageDir: repoStage,
          ...(signal === undefined ? {} : { signal }),
          deps: fDeps,
        });

        const scanRoot =
          parsed.value.subdir === undefined ? repoDir : await resolveSafeChildDir(repoDir, parsed.value.subdir);
        if (scanRoot === null) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'The requested subfolder was not found in the repository.',
            SKILL_REFUSAL_REASONS.sourceMissing,
          );
        }

        const skippedHooksOrMcp = await detectHooksOrMcp(scanRoot);
        const fallbackName =
          parsed.value.subdir === undefined ? repoFallbackNameFromUrl(parsed.value.url) : basename(scanRoot);
        const candidates = await discoverSkillsInDir(scanRoot, { fallbackName });
        const { skills, skippedReserved } = await this.scanCandidates(candidates, parsed.value.subdir === undefined);
        return {
          sourceLabel: parsed.value.raw,
          resolvedSha: sha,
          sourceProvenanceBase: {
            kind: 'git',
            raw: parsed.value.raw,
            url: parsed.value.url,
            ...(parsed.value.ref === undefined ? {} : { ref: parsed.value.ref }),
            ...(parsed.value.subdir === undefined ? {} : { subdir: parsed.value.subdir }),
            sha,
          },
          policyCheck: { kind: 'git', url: parsed.value.url, requestedRef: parsed.value.ref },
          skills,
          skippedHooksOrMcp,
          warnings: buildWarnings(skippedHooksOrMcp, skills, skippedReserved),
        };
      });
    }

    if (source.kind === 'local') {
      const localStage = join(stageDir, 'local');
      const staged = await stageLocalFolder({
        sourcePath: source.path,
        stageDir: localStage,
        rules: this.workFolderRules,
      });
      const candidates = await discoverSkillsInDir(localStage, { fallbackName: staged.rootFallbackName });
      const { skills, skippedReserved } = await this.scanCandidates(candidates, false);
      return {
        sourceLabel: staged.realSourcePath,
        sourceProvenanceBase: {
          kind: 'local',
          path: staged.realSourcePath,
        },
        policyCheck: null,
        skills,
        skippedHooksOrMcp: staged.skippedHooksOrMcp,
        warnings: buildWarnings(staged.skippedHooksOrMcp, skills, skippedReserved),
      };
    }

    // `source.kind === 'marketplace'`
    const resolved = await resolveMarketplacePlugin(source.marketplace, source.plugin, mDeps, signal);
    if (resolved === null) {
      throw new ApiError(
        'E_NOT_FOUND',
        `Plugin "${source.plugin}" was not found in marketplace "${source.marketplace}".`,
        SKILL_REFUSAL_REASONS.sourceMissing,
      );
    }
    if (
      expectedMarketplaceSource !== undefined &&
      !this.matchesMarketplaceIdentity(expectedMarketplaceSource, resolved)
    ) {
      throw ApiError.conflict(
        'This marketplace skill now points to a different repository or folder. Remove and reinstall it to review the new source.',
        SKILL_REFUSAL_REASONS.conflict,
      );
    }
    const { entry, sourceInfo, cacheDir } = resolved;
    if (entry.sourceKind === 'unsupported') {
      throw new ApiError(
        'E_BAD_REQUEST',
        'This marketplace plugin uses an unsupported source type.',
        SKILL_REFUSAL_REASONS.invalidSource,
      );
    }

    const marketplaceIdentity =
      sourceInfo.kind === 'git' && sourceInfo.url !== undefined
        ? { marketplaceUrl: normalizeGitUrlForPolicy(sourceInfo.url) }
        : sourceInfo.kind === 'local' && sourceInfo.path !== undefined
          ? { marketplacePath: realFolder(sourceInfo.path) }
          : {};

    if (entry.sourceKind === 'external-git') {
      return await this.withRemoteFetchSlot(async () => {
        const policy = await this.loadRemotePolicy(inspectCwd, signal);
        if (entry.sourceUrl === undefined) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Marketplace plugin does not specify a repository URL. Refresh the marketplace and try again.',
            SKILL_REFUSAL_REASONS.sourceMissing,
          );
        }
        const parsed = parseGitSourceInput(entry.sourceUrl, { allowFileProtocol: this.allowFileProtocol });
        if (!parsed.ok) {
          throw new ApiError('E_BAD_REQUEST', parsed.message, SKILL_REFUSAL_REASONS.invalidSource);
        }
        const refToUse = entry.sourceSha ?? entry.sourceRef ?? parsed.value.ref;
        if (refToUse !== undefined && !isValidGitRef(refToUse)) {
          throw new ApiError('E_BAD_REQUEST', 'Invalid Git reference.', SKILL_REFUSAL_REASONS.invalidSource);
        }
        checkRemotePolicy(policy, parsed.value.url, refToUse);

        const subdir = entry.sourceSubdir ?? parsed.value.subdir;
        const repoStage = join(stageDir, 'repo');
        const { repoDir, sha } = await cloneToStage({
          url: parsed.value.url,
          ...(refToUse === undefined ? {} : { ref: refToUse }),
          ...(subdir === undefined || subdir === '' ? {} : { subdir }),
          stageDir: repoStage,
          ...(signal === undefined ? {} : { signal }),
          deps: fDeps,
        });

        const scanRoot = subdir === undefined ? repoDir : await resolveSafeChildDir(repoDir, subdir);
        if (scanRoot === null) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'The plugin subfolder was not found in its repository.',
            SKILL_REFUSAL_REASONS.sourceMissing,
          );
        }
        const skippedHooksOrMcp = await detectHooksOrMcp(scanRoot);
        const candidates = await discoverSkillsInDir(scanRoot, {
          ...(entry.explicitSkillDirs === undefined ? {} : { explicitSkillDirs: entry.explicitSkillDirs }),
          fallbackName: entry.name,
        });
        const { skills, skippedReserved } = await this.scanCandidates(candidates, subdir === undefined);
        return {
          sourceLabel: `${entry.marketplace}/${entry.name}`,
          resolvedSha: sha,
          sourceProvenanceBase: {
            kind: 'marketplace',
            marketplace: entry.marketplace,
            plugin: entry.name,
            sourceKind: 'external-git',
            ...marketplaceIdentity,
            sourceUrl: parsed.value.url,
            ...(subdir === undefined ? {} : { subdir }),
            sha,
          },
          policyCheck: { kind: 'marketplace-git', url: parsed.value.url, requestedRef: refToUse },
          skills,
          skippedHooksOrMcp,
          warnings: buildWarnings(skippedHooksOrMcp, skills, skippedReserved),
        };
      });
    }

    // `entry.sourceKind === 'local'` (vendored inside a git-backed marketplace repository or a local marketplace folder)
    if (sourceInfo.kind === 'git') {
      return await this.withRemoteFetchSlot(async () => {
        const policy = await this.loadRemotePolicy(inspectCwd, signal);
        if (cacheDir === undefined) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Marketplace cache is not available locally. Refresh the marketplace and try again.',
            SKILL_REFUSAL_REASONS.sourceMissing,
          );
        }

        if (entry.sourceSha !== undefined) {
          if (!isFullCommitSha(entry.sourceSha)) {
            throw new ApiError(
              'E_BAD_REQUEST',
              'Marketplace plugin specifies an invalid commit SHA.',
              SKILL_REFUSAL_REASONS.invalidSource,
            );
          }
          checkRemotePolicy(policy, sourceInfo.url ?? null, entry.sourceSha);
        } else {
          // Rejects immediately with `require-sha` when `policy.requireSha` is true.
          checkRemotePolicy(policy, sourceInfo.url ?? null, undefined);
        }

        if (sourceInfo.url === undefined) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Marketplace cache does not match the configured repository. Refresh the marketplace and try again.',
            SKILL_REFUSAL_REASONS.sourceMissing,
          );
        }
        const actualOrigin = await readGitOriginUrl(cacheDir);
        if (
          actualOrigin === null ||
          normalizeGitUrlForPolicy(actualOrigin) !== normalizeGitUrlForPolicy(sourceInfo.url)
        ) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Marketplace cache does not match the configured repository. Refresh the marketplace and try again.',
            SKILL_REFUSAL_REASONS.sourceMissing,
          );
        }

        const targetSha =
          entry.sourceSha !== undefined
            ? entry.sourceSha.toLowerCase()
            : await readLocalRepoHeadSha({ repoDir: cacheDir, ...(signal === undefined ? {} : { signal }) }, fDeps);

        const repoStage = join(stageDir, 'repo');
        const { repoDir, sha } = await stageGitCommitFromLocalRepo(
          {
            repoDir: cacheDir,
            sha: targetSha,
            ...(entry.sourceSubdir === undefined || entry.sourceSubdir === '' ? {} : { subdir: entry.sourceSubdir }),
            stageDir: repoStage,
            ...(signal === undefined ? {} : { signal }),
          },
          fDeps,
        );

        const pluginRoot = await resolveSafeChildDir(repoDir, entry.sourceSubdir ?? '');
        if (pluginRoot === null) {
          throw new ApiError(
            'E_NOT_FOUND',
            'Plugin folder was not found in the marketplace commit.',
            SKILL_REFUSAL_REASONS.sourceMissing,
          );
        }
        const localStage = join(stageDir, 'local');
        const staged = await stageSkillSourceDir({
          sourceRoot: pluginRoot,
          stageDir: localStage,
          ...(entry.explicitSkillDirs === undefined ? {} : { explicitSkillDirs: entry.explicitSkillDirs }),
          ignoreRootGit: true,
        });
        const candidates = await discoverSkillsInDir(localStage, {
          ...(staged.explicitStagedDirs === undefined ? {} : { explicitSkillDirs: staged.explicitStagedDirs }),
          fallbackName: entry.name,
        });
        const { skills, skippedReserved } = await this.scanCandidates(candidates, false);
        return {
          sourceLabel: `${entry.marketplace}/${entry.name}`,
          resolvedSha: sha,
          sourceProvenanceBase: {
            kind: 'marketplace',
            marketplace: entry.marketplace,
            plugin: entry.name,
            sourceKind: 'local',
            ...marketplaceIdentity,
            ...(sourceInfo.url === undefined ? {} : { sourceUrl: sourceInfo.url }),
            ...(entry.sourceSubdir === undefined || entry.sourceSubdir === '' ? {} : { subdir: entry.sourceSubdir }),
            sha,
          },
          policyCheck: { kind: 'marketplace-git', url: sourceInfo.url ?? null, requestedRef: entry.sourceSha },
          skills,
          skippedHooksOrMcp: staged.skippedHooksOrMcp,
          warnings: buildWarnings(staged.skippedHooksOrMcp, skills, skippedReserved),
        };
      });
    }

    // Local-folder marketplace (`sourceInfo.kind === 'local'`): works even if `mlx-agent inspect` is unavailable,
    // still respects lockdown from `inspect` or local policy layers, and never claims a catalog `entry.sourceSha`.
    const { policy: localPolicy, managedSettingsPath } = await this.loadLocalMarketplacePolicy(
      inspectCwd,
      signal,
      mDeps,
    );
    if (localPolicy.lockdownSources.length > 0) {
      checkRemotePolicy(localPolicy, null, undefined);
    }
    if (cacheDir === undefined) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Local marketplace folder is not available.',
        SKILL_REFUSAL_REASONS.sourceMissing,
      );
    }
    const pluginRoot = await resolveSafeChildDir(cacheDir, entry.sourceSubdir ?? '');
    if (pluginRoot === null) {
      throw new ApiError(
        'E_NOT_FOUND',
        'Plugin folder was not found in the local marketplace.',
        SKILL_REFUSAL_REASONS.sourceMissing,
      );
    }
    const localStage = join(stageDir, 'local');
    const staged = await stageSkillSourceDir({
      sourceRoot: pluginRoot,
      stageDir: localStage,
      ...(entry.explicitSkillDirs === undefined ? {} : { explicitSkillDirs: entry.explicitSkillDirs }),
      ignoreRootGit: true,
    });
    const candidates = await discoverSkillsInDir(localStage, {
      ...(staged.explicitStagedDirs === undefined ? {} : { explicitSkillDirs: staged.explicitStagedDirs }),
      fallbackName: entry.name,
    });
    const { skills, skippedReserved } = await this.scanCandidates(candidates, false);
    return {
      sourceLabel: `${entry.marketplace}/${entry.name}`,
      sourceProvenanceBase: {
        kind: 'marketplace',
        marketplace: entry.marketplace,
        plugin: entry.name,
        sourceKind: 'local',
        ...marketplaceIdentity,
        ...(entry.sourceSubdir === undefined || entry.sourceSubdir === '' ? {} : { subdir: entry.sourceSubdir }),
      },
      policyCheck: {
        kind: 'marketplace-local',
        ...(managedSettingsPath === undefined ? {} : { managedSettingsPath }),
      },
      skills,
      skippedHooksOrMcp: staged.skippedHooksOrMcp,
      warnings: buildWarnings(staged.skippedHooksOrMcp, skills, skippedReserved),
    };
  }

  private async scanCandidates(
    candidates: Awaited<ReturnType<typeof discoverSkillsInDir>>,
    allowRootGit: boolean,
  ): Promise<{ skills: ScannedSkill[]; skippedReserved: string[] }> {
    const scanned: ScannedSkill[] = [];
    const seenNames = new Set<string>();
    const skippedReservedSet = new Set<string>();
    for (const candidate of candidates) {
      const skill = await scanSkillDirectory(candidate.dir, candidate.fallbackName, {
        ignoreRootGit: allowRootGit && candidate.isRootSkill,
        skipPluginDescriptors: candidate.isRootSkill,
        relDir: candidate.relDir,
        platform: this.platform,
      });
      if (isReservedSkillName(skill.name)) {
        skippedReservedSet.add(skill.name);
        continue;
      }
      if (seenNames.has(skill.name)) {
        throw new ApiError(
          'E_BAD_REQUEST',
          `Source contains duplicate skills named "${skill.name}".`,
          SKILL_REFUSAL_REASONS.invalidSkill,
        );
      }
      seenNames.add(skill.name);
      scanned.push(skill);
    }
    const skippedReserved = [...skippedReservedSet].sort();
    if (scanned.length === 0 && skippedReserved.length > 0) {
      throw new ApiError(
        'E_BAD_REQUEST',
        `Skill name "${skippedReserved[0]}" is invalid or reserved.`,
        SKILL_REFUSAL_REASONS.invalidSkill,
      );
    }
    scanned.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    return { skills: scanned, skippedReserved };
  }

  /** Step 1 of installation: stage, scan skills-only, detect hooks/MCPs, and cache preview plan for commit. */
  async plan(req: PlanSkillRequest, signal?: AbortSignal): Promise<SkillPlanResponse> {
    if (this.disposed) {
      throw ApiError.unavailable('Skills service is shutting down.');
    }
    const run = (async (): Promise<SkillPlanResponse> => {
      await this.ensureStartupReap();
      await this.pruneExpiredPlans();
      if (this.disposed) {
        throw ApiError.unavailable('Skills service is shutting down.');
      }
      const target = await this.resolveTarget(req.target.scope, req.target.project);
      await assertSafeTargetDirs(target, this.workFolderRules);
      const projectIdentity =
        target.scope === 'project' && target.projectRoot !== undefined ? await dirIdentity(target.projectRoot) : null;
      if (target.scope === 'project' && projectIdentity === null) {
        throw ApiError.conflict(
          'Project folder is no longer valid. Check the source again.',
          SKILL_REFUSAL_REASONS.conflict,
        );
      }

      await mkdir(this.paths.skillsStage, { recursive: true, mode: 0o700 });
      await chmod(this.paths.skillsStage, 0o700);
      const planId = randomUUID();
      const stageDir = join(this.paths.skillsStage, planId);
      this.activeStageDirs.add(planId);
      await mkdir(stageDir, { recursive: true, mode: 0o700 });
      await chmod(stageDir, 0o700);

      try {
        const workDir = join(stageDir, 'work');
        await mkdir(workDir, { recursive: true, mode: 0o700 });
        await chmod(workDir, 0o700);
        let outcome: StagedSourceOutcome;
        let compactedSkills: ScannedSkill[];
        try {
          const fetchAbort = this.createLinkedFetchAbort(signal);
          try {
            outcome = await this.stageAndScanSource(
              req.source,
              target.inspectCwd,
              workDir,
              fetchAbort.controller.signal,
            );
          } catch (error) {
            if (this.disposed && signal?.aborted !== true) {
              throw ApiError.unavailable('Skills service is shutting down.');
            }
            throw error;
          } finally {
            fetchAbort.cleanup();
          }
          if (this.disposed) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          if (outcome.skills.length === 0) {
            throw new ApiError(
              'E_BAD_REQUEST',
              'No valid SKILL.md folders were found in this source.',
              SKILL_REFUSAL_REASONS.noSkillsFound,
            );
          }

          // Compact preview staging so ONLY verified skill files remain on disk under `stageDir/skills/<name>`.
          const skillsStageRoot = join(stageDir, 'skills');
          await mkdir(skillsStageRoot, { recursive: true, mode: 0o700 });
          await chmod(skillsStageRoot, 0o700);
          compactedSkills = [];
          for (const skill of outcome.skills) {
            const compactDir = join(skillsStageRoot, skill.name);
            await copyVerifiedSkillFiles(skill, compactDir, this.platform);
            compactedSkills.push({
              ...skill,
              sourceDir: compactDir,
              ignoreRootGit: false,
              skipPluginDescriptors: false,
            });
          }
        } finally {
          // Immediately discard git checkout, `.git` objects, and any unrelated/skipped files before returning `planId`.
          await rm(workDir, { recursive: true, force: true }).catch(() => {});
        }

        if (target.scope === 'project' && target.projectRoot !== undefined) {
          await this.assertProjectUnchanged(target.projectRoot, projectIdentity);
        }

        const plannedSkills: PlannedSkill[] = [];
        const skillMap = new Map<string, CachedPlannedSkill>();
        for (const skill of compactedSkills) {
          const dest = join(target.targetDir, skill.name);
          const destSt = await lstatOrNull(dest);
          const existedAtPlan = destSt !== null;
          let existingSnapshotAtPlan: SkillDirSnapshot | null = null;
          if (destSt !== null && !destSt.isSymbolicLink() && destSt.isDirectory()) {
            existingSnapshotAtPlan = await snapshotInstalledSkillDir(dest, this.platform);
          }
          skillMap.set(skill.name, {
            scanned: skill,
            existedAtPlan,
            existingSnapshotAtPlan,
          });
          const conflict = existedAtPlan;
          const conflictManaged =
            conflict && (await this.registry.find(target.scope, target.targetRoot, skill.name)) !== null;
          plannedSkills.push({
            name: skill.name,
            description: skill.description,
            ...(skill.argumentHint === undefined ? {} : { argumentHint: skill.argumentHint }),
            userInvocable: skill.userInvocable,
            ...(skill.whenToUse === undefined ? {} : { whenToUse: skill.whenToUse }),
            files: skill.files,
            totalBytes: skill.totalBytes,
            hasScripts: skill.hasScripts,
            relDir: skill.relDir,
            conflict,
            conflictManaged,
          });
        }

        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }

        // Evict oldest active plan if at capacity.
        if (this.plans.size >= MAX_ACTIVE_PLANS) {
          let oldestId: string | null = null;
          let oldestAt = Infinity;
          for (const [id, existing] of this.plans) {
            if (existing.createdAt < oldestAt) {
              oldestAt = existing.createdAt;
              oldestId = id;
            }
          }
          if (oldestId !== null) {
            const evicted = this.plans.get(oldestId);
            this.plans.delete(oldestId);
            if (evicted !== undefined) {
              await rm(evicted.stageDir, { recursive: true, force: true }).catch(() => {});
            }
          }
        }

        const createdAt = this.now();
        const expiresAt = createdAt + this.planTtlMs;
        this.plans.set(planId, {
          planId,
          createdAt,
          expiresAt,
          stageDir,
          scope: target.scope,
          targetRoot: target.targetRoot,
          targetDir: target.targetDir,
          inspectCwd: target.inspectCwd,
          ...(target.projectRoot === undefined ? {} : { projectRoot: target.projectRoot }),
          projectIdentity,
          sourceLabel: outcome.sourceLabel,
          ...(outcome.resolvedSha === undefined ? {} : { resolvedSha: outcome.resolvedSha }),
          sourceProvenanceBase: outcome.sourceProvenanceBase,
          policyCheck: outcome.policyCheck,
          skills: skillMap,
          skippedHooksOrMcp: outcome.skippedHooksOrMcp,
          warnings: outcome.warnings,
        });
        this.activeStageDirs.delete(planId);

        return {
          planId,
          expiresAt,
          scope: target.scope,
          targetDir: target.targetDir,
          sourceLabel: outcome.sourceLabel,
          ...(outcome.resolvedSha === undefined ? {} : { resolvedSha: outcome.resolvedSha }),
          skills: plannedSkills,
          warnings: outcome.warnings,
        };
      } catch (error) {
        this.activeStageDirs.delete(planId);
        await rm(stageDir, { recursive: true, force: true }).catch(() => {});
        throw error;
      }
    })();

    this.inFlightPlans.add(run);
    try {
      return await run;
    } finally {
      this.inFlightPlans.delete(run);
    }
  }

  /** Step 2 of installation: re-verifies policy, staged hashes (TOCTOU guard), and atomically copies selected skills. */
  async install(req: SkillInstallRequest, signal?: AbortSignal): Promise<SkillInstallResponse> {
    if (this.disposed) {
      throw ApiError.unavailable('Skills service is shutting down.');
    }
    if (signal?.aborted) {
      throw abortedError();
    }
    this.activeMutations += 1;
    try {
      return await this.enqueue(async () => {
        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        await this.pruneExpiredPlans();
        const plan = this.plans.get(req.planId);
        if (plan === undefined || this.now() > plan.expiresAt) {
          if (plan !== undefined) {
            this.plans.delete(req.planId);
            await rm(plan.stageDir, { recursive: true, force: true }).catch(() => {});
          }
          throw new ApiError(
            'E_BAD_REQUEST',
            'This install preview has expired. Inspect the source again.',
            SKILL_REFUSAL_REASONS.planExpired,
          );
        }

        const selectedUnique = [...new Set(req.selectedNames)];
        if (selectedUnique.length === 0) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Select at least one skill to install.',
            SKILL_REFUSAL_REASONS.invalidSkill,
          );
        }

        if (req.overwriteNames !== undefined) {
          for (const name of req.overwriteNames) {
            if (!isInstallableSkillName(name)) {
              throw new ApiError('E_BAD_REQUEST', `Invalid skill name "${name}".`, SKILL_REFUSAL_REASONS.invalidSkill);
            }
          }
        }

        const toInstall: CachedPlannedSkill[] = [];
        for (const name of selectedUnique) {
          if (!isInstallableSkillName(name)) {
            throw new ApiError('E_BAD_REQUEST', `Invalid skill name "${name}".`, SKILL_REFUSAL_REASONS.invalidSkill);
          }
          const planned = plan.skills.get(name);
          if (planned === undefined) {
            throw new ApiError(
              'E_BAD_REQUEST',
              `Skill "${name}" is not part of this preview.`,
              SKILL_REFUSAL_REASONS.invalidSkill,
            );
          }
          toInstall.push(planned);
        }

        // Re-verify project directory identity & validity before running remote policy or touching disk.
        if (plan.scope === 'project') {
          if (plan.projectRoot === undefined) {
            throw ApiError.conflict(
              'Project folder is no longer valid. Check the source again.',
              SKILL_REFUSAL_REASONS.conflict,
            );
          }
          await this.assertProjectUnchanged(plan.projectRoot, plan.projectIdentity);
        }

        // Re-verify remote marketplace policy before touching disk or writing a journal.
        if (plan.policyCheck !== null) {
          const fetchAbort = this.createLinkedFetchAbort(signal);
          let policy: RemotePolicy;
          try {
            policy =
              plan.policyCheck.kind === 'marketplace-local'
                ? (
                    await this.loadLocalMarketplacePolicy(
                      plan.inspectCwd,
                      fetchAbort.controller.signal,
                      undefined,
                      plan.policyCheck.managedSettingsPath,
                    )
                  ).policy
                : await this.loadRemotePolicy(plan.inspectCwd, fetchAbort.controller.signal);
          } catch (error) {
            if (this.disposed && signal?.aborted !== true) {
              throw ApiError.unavailable('Skills service is shutting down.');
            }
            throw error;
          } finally {
            fetchAbort.cleanup();
          }
          if (this.disposed) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          if (signal?.aborted) {
            throw abortedError();
          }
          if (plan.policyCheck.kind === 'marketplace-local') {
            if (policy.lockdownSources.length > 0) {
              checkRemotePolicy(policy, null, undefined);
            }
          } else {
            checkRemotePolicy(policy, plan.policyCheck.url, plan.policyCheck.requestedRef);
          }
        }

        // TOCTOU verification: re-scan every selected staged dir and verify hashes and execute bits match the reviewed snapshot.
        for (const entry of toInstall) {
          const skill = entry.scanned;
          let rechecked: ScannedSkill;
          try {
            rechecked = await scanSkillDirectory(skill.sourceDir, skill.name, {
              ignoreRootGit: skill.ignoreRootGit,
              skipPluginDescriptors: skill.skipPluginDescriptors,
              relDir: skill.relDir,
              platform: this.platform,
              rejectReserved: true,
            });
          } catch (error) {
            if (error instanceof ApiError && error.reason === SKILL_REFUSAL_REASONS.symlinkBlocked) throw error;
            throw new ApiError(
              'E_CONFLICT',
              'Staged files changed before installation. Please inspect again.',
              SKILL_REFUSAL_REASONS.planExpired,
            );
          }
          const modesMatch =
            rechecked.files.length === skill.files.length &&
            rechecked.files.every(
              (f, idx) =>
                f.path === skill.files[idx]?.path &&
                (f.executable === true) === (skill.files[idx]?.executable === true),
            );
          if (rechecked.name !== skill.name || !hashesEqual(rechecked.hashes, skill.hashes) || !modesMatch) {
            throw new ApiError(
              'E_CONFLICT',
              'Staged files changed before installation. Please inspect again.',
              SKILL_REFUSAL_REASONS.planExpired,
            );
          }
        }

        // Target safety, journal recovery, & post-preview destination verification before writing anything.
        if (plan.scope === 'project' && plan.projectRoot !== undefined) {
          await this.assertProjectUnchanged(plan.projectRoot, plan.projectIdentity);
        }
        await assertSafeTargetDirs(
          {
            scope: plan.scope,
            targetRoot: plan.targetRoot,
            targetDir: plan.targetDir,
            ...(plan.projectRoot === undefined ? {} : { projectRoot: plan.projectRoot }),
          },
          this.workFolderRules,
        );
        await this.recoverFromJournalUnlocked({ requireTargetKey: targetKey(plan.scope, plan.targetRoot) });

        const approvedOverwrite = new Set<string>(
          req.overwriteNames ??
            (req.overwrite === true
              ? [...plan.skills.values()].filter((entry) => entry.existedAtPlan).map((entry) => entry.scanned.name)
              : []),
        );

        interface PlannedSwapSpec {
          entry: CachedPlannedSkill;
          dest: string;
          tmpPath: string;
          backupPath?: string;
          quarantinePath: string;
          allowOverwrite: boolean;
          expectedSnapshot: SkillDirSnapshot | null;
        }
        const swapSpecs: PlannedSwapSpec[] = [];

        for (const entry of toInstall) {
          const skill = entry.scanned;
          const dest = join(plan.targetDir, skill.name);
          const existingSt = await lstatOrNull(dest);
          if (existingSt !== null && existingSt.isSymbolicLink()) {
            throw new ApiError(
              'E_BAD_REQUEST',
              `Refusing to overwrite symbolic link at "${skill.name}".`,
              SKILL_REFUSAL_REASONS.symlinkBlocked,
            );
          }
          const tmpPath = join(plan.targetDir, `.tmp-${skill.name}-${randomBytes(6).toString('hex')}`);
          const quarantinePath = join(plan.targetDir, `.rollback-${skill.name}-${randomBytes(6).toString('hex')}`);
          if (!entry.existedAtPlan) {
            if (existingSt !== null) {
              throw ApiError.conflict(
                `Destination "${skill.name}" appeared after preview. Check the source again.`,
                SKILL_REFUSAL_REASONS.conflict,
              );
            }
            swapSpecs.push({
              entry,
              dest,
              tmpPath,
              quarantinePath,
              allowOverwrite: false,
              expectedSnapshot: null,
            });
            continue;
          }

          if (!approvedOverwrite.has(skill.name)) {
            throw ApiError.conflict(`Skill "${skill.name}" already exists.`, SKILL_REFUSAL_REASONS.conflict);
          }
          if (existingSt === null) {
            throw ApiError.conflict(
              `Existing skill "${skill.name}" changed on disk since preview. Check the source again.`,
              SKILL_REFUSAL_REASONS.conflict,
            );
          }
          const currentSnapshot = await snapshotInstalledSkillDir(dest, this.platform);
          if (
            entry.existingSnapshotAtPlan === null ||
            currentSnapshot === null ||
            !snapshotsEqual(currentSnapshot, entry.existingSnapshotAtPlan, this.platform)
          ) {
            throw ApiError.conflict(
              `Existing skill "${skill.name}" changed on disk since preview. Check the source again.`,
              SKILL_REFUSAL_REASONS.conflict,
            );
          }
          swapSpecs.push({
            entry,
            dest,
            tmpPath,
            backupPath: join(plan.targetDir, `.old-${skill.name}-${randomBytes(6).toString('hex')}`),
            quarantinePath,
            allowOverwrite: true,
            expectedSnapshot: entry.existingSnapshotAtPlan,
          });
        }

        // Pre-flight registry check before mutating any skill directory on disk.
        await this.registry.assertWritable();
        const existingEntries = await this.registry.forTarget(plan.scope, plan.targetRoot);
        const existingByName = new Map(existingEntries.map((item) => [item.name, item]));

        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        if (plan.scope === 'project' && plan.projectRoot !== undefined) {
          await this.assertProjectUnchanged(plan.projectRoot, plan.projectIdentity);
        }

        const targetRootIdentity = await ensureTargetRootIdentity(plan.targetRoot, plan.scope === 'user');
        if (plan.scope === 'project' && plan.projectRoot !== undefined) {
          await this.assertProjectUnchanged(plan.projectRoot, plan.projectIdentity);
        }
        await assertSafeTargetDirs(
          {
            scope: plan.scope,
            targetRoot: plan.targetRoot,
            targetDir: plan.targetDir,
            ...(plan.projectRoot === undefined ? {} : { projectRoot: plan.projectRoot }),
          },
          this.workFolderRules,
        );

        const txId = randomUUID();
        const journalOps: SkillJournalOp[] = swapSpecs.map((spec) => ({
          name: spec.entry.scanned.name,
          dest: spec.dest,
          tmpPath: spec.tmpPath,
          ...(spec.backupPath === undefined ? {} : { backupPath: spec.backupPath }),
          quarantinePath: spec.quarantinePath,
          existedBefore: spec.allowOverwrite,
          expectedPostHashes: spec.entry.scanned.hashes,
          expectedPostExecutables: executablesFromFiles(spec.entry.scanned.files),
        }));
        await this.journal.put({
          version: 1,
          txId,
          kind: 'install',
          scope: plan.scope,
          targetRoot: plan.targetRoot,
          targetDir: plan.targetDir,
          ...(plan.projectRoot === undefined ? {} : { projectRoot: plan.projectRoot }),
          ...(plan.projectIdentity === null ? {} : { projectIdentity: plan.projectIdentity }),
          targetRootIdentity,
          ops: journalOps,
        });

        const verifyParents = async (): Promise<void> => {
          await this.verifySwapParents(
            {
              scope: plan.scope,
              targetRoot: plan.targetRoot,
              targetDir: plan.targetDir,
              ...(plan.projectRoot === undefined ? {} : { projectRoot: plan.projectRoot }),
            },
            plan.projectIdentity,
            targetRootIdentity,
          );
        };

        const swaps: StagedSwap[] = [];
        const installed: string[] = [];
        const now = this.now();
        try {
          for (const spec of swapSpecs) {
            const skill = spec.entry.scanned;
            swaps.push(
              await stageAndSwapIn(plan.targetDir, skill, {
                allowOverwrite: spec.allowOverwrite,
                expectedSnapshot: spec.expectedSnapshot,
                tmpPath: spec.tmpPath,
                ...(spec.backupPath === undefined ? {} : { backupPath: spec.backupPath }),
                quarantinePath: spec.quarantinePath,
                platform: this.platform,
                verifyParents,
              }),
            );
            installed.push(skill.name);
          }
          const nextEntries: SkillProvenance[] = toInstall.map((entry) => {
            const skill = entry.scanned;
            return {
              scope: plan.scope,
              targetRoot: plan.targetRoot,
              name: skill.name,
              source: plan.sourceProvenanceBase,
              installedAt: existingByName.get(skill.name)?.installedAt ?? now,
              updatedAt: now,
              files: skill.hashes,
              executables: executablesFromFiles(skill.files),
              ...(plan.skippedHooksOrMcp.length > 0 ? { skippedHooksOrMcp: [...plan.skippedHooksOrMcp] } : {}),
              lastTxId: txId,
            };
          });
          await this.registry.upsertMany(nextEntries);
        } catch (error) {
          let parentsSafe = true;
          try {
            await verifyParents();
          } catch {
            parentsSafe = false;
          }
          let rolledBack = false;
          if (parentsSafe) {
            rolledBack = await rollbackSwaps(swaps, this.platform);
            for (const spec of swapSpecs) {
              if ((await lstatOrNull(spec.tmpPath)) !== null) rolledBack = false;
              if (spec.backupPath !== undefined && (await lstatOrNull(spec.backupPath)) !== null) rolledBack = false;
              if ((await lstatOrNull(spec.quarantinePath)) !== null) rolledBack = false;
            }
          }
          if (rolledBack) {
            await this.journal.remove(txId).catch(() => {});
          }
          throw error;
        }

        const committed = await commitSwaps(swaps);
        if (committed) {
          await this.journal.remove(txId).catch(() => {});
        }
        this.plans.delete(req.planId);
        await rm(plan.stageDir, { recursive: true, force: true }).catch(() => {});
        return { installed };
      }, signal);
    } finally {
      this.activeMutations -= 1;
    }
  }

  /** Cancels a staged install plan and immediately deletes its temporary folder. Returns true if a plan was active. */
  async cancelPlan(planId: string): Promise<boolean> {
    const plan = this.plans.get(planId);
    if (plan === undefined) return false;
    this.plans.delete(planId);
    await rm(plan.stageDir, { recursive: true, force: true }).catch(() => {});
    return true;
  }

  /** Checks managed skills in the requested scope for upstream updates and local modifications. */
  async checkUpdates(scope: SkillScope, projectPath?: string, signal?: AbortSignal): Promise<CheckUpdatesResponse> {
    const fetchAbort = this.createLinkedFetchAbort(signal);
    const linkedSignal = fetchAbort.controller.signal;
    try {
      const target = await this.resolveTarget(scope, projectPath);
      await assertSafeTargetDirs(target, this.workFolderRules);
      const [fDeps, mDeps, managed] = await Promise.all([
        this.fetcherDeps(),
        this.marketplaceDeps(),
        this.registry.forTarget(scope, target.targetRoot),
      ]);

      const hasRemoteChecks = managed.some(
        (entry) =>
          entry.source.kind === 'git' ||
          (entry.source.kind === 'marketplace' &&
            (entry.source.sourceKind === 'external-git' ||
              entry.source.sourceUrl !== undefined ||
              entry.source.marketplaceUrl !== undefined ||
              !(entry.source.sourceKind === 'local' && entry.source.marketplacePath !== undefined))),
      );
      const runChecks = async (): Promise<SkillUpdateCandidate[]> => {
        let remotePolicy: RemotePolicy | null = null;
        let remotePolicyUnavailable = false;
        if (hasRemoteChecks) {
          try {
            remotePolicy = await this.loadRemotePolicy(target.inspectCwd, linkedSignal);
          } catch (error) {
            if (this.disposed && signal?.aborted !== true) {
              throw ApiError.unavailable('Skills service is shutting down.');
            }
            if (
              signal?.aborted === true ||
              (error instanceof ApiError && error.reason === SKILL_REFUSAL_REASONS.aborted)
            ) {
              throw error;
            }
            remotePolicyUnavailable = true;
          }
        }
        const isRemoteAllowed = (remoteUrl: string | null): boolean => {
          if (remotePolicyUnavailable || remotePolicy === null) return false;
          try {
            checkRemotePolicy(remotePolicy, remoteUrl, undefined, { enforceRequireSha: false });
            return true;
          } catch {
            return false;
          }
        };

        const updates: SkillUpdateCandidate[] = [];
        for (const entry of managed) {
          const skillDir = join(target.targetDir, entry.name);
          const currentSnapshot = await snapshotInstalledSkillDir(skillDir, this.platform);
          if (currentSnapshot === null && (await lstatOrNull(skillDir)) === null) {
            continue;
          }
          const expectedProvSnapshot = {
            hashes: entry.files,
            ...(entry.executables === undefined ? {} : { executables: entry.executables }),
          };
          const modifiedLocally =
            currentSnapshot === null || !snapshotsEqual(currentSnapshot, expectedProvSnapshot, this.platform);
          const origin = provenanceOrigin(entry.source);

          if (entry.source.kind === 'git') {
            if (!isRemoteAllowed(entry.source.url)) {
              updates.push({
                name: entry.name,
                origin,
                currentSha: entry.source.sha,
                latestSha: null,
                hasUpdate: false,
                modifiedLocally,
                checkError: SKILL_REFUSAL_REASONS.policyBlocked,
              });
              continue;
            }
            if (entry.source.ref !== undefined && !isValidGitRef(entry.source.ref)) {
              updates.push({
                name: entry.name,
                origin,
                currentSha: entry.source.sha,
                latestSha: null,
                hasUpdate: false,
                modifiedLocally,
                checkError: SKILL_REFUSAL_REASONS.invalidSource,
              });
              continue;
            }
            const res = await checkRemoteHead({
              url: entry.source.url,
              ...(entry.source.ref === undefined ? {} : { ref: entry.source.ref }),
              signal: linkedSignal,
              deps: fDeps,
            });
            if (!res.ok) {
              updates.push({
                name: entry.name,
                origin,
                currentSha: entry.source.sha,
                latestSha: null,
                hasUpdate: false,
                modifiedLocally,
                checkError: res.reason,
              });
            } else {
              updates.push({
                name: entry.name,
                origin,
                currentSha: entry.source.sha,
                latestSha: res.sha,
                hasUpdate: res.sha.toLowerCase() !== entry.source.sha.toLowerCase(),
                modifiedLocally,
              });
            }
            continue;
          }

          if (entry.source.kind === 'marketplace') {
            if (
              entry.source.sourceKind === 'external-git' ||
              entry.source.sourceUrl !== undefined ||
              entry.source.marketplaceUrl !== undefined
            ) {
              const provRemoteUrl = entry.source.sourceUrl ?? entry.source.marketplaceUrl ?? null;
              if (!isRemoteAllowed(provRemoteUrl)) {
                updates.push({
                  name: entry.name,
                  origin,
                  currentSha: entry.source.sha ?? null,
                  latestSha: null,
                  hasUpdate: false,
                  modifiedLocally,
                  checkError: SKILL_REFUSAL_REASONS.policyBlocked,
                });
                continue;
              }
            }
            const resolved = await resolveMarketplacePlugin(
              entry.source.marketplace,
              entry.source.plugin,
              mDeps,
              linkedSignal,
            );
            if (resolved === null) {
              updates.push({
                name: entry.name,
                origin,
                currentSha: entry.source.sha ?? null,
                latestSha: null,
                hasUpdate: false,
                modifiedLocally,
                checkError: SKILL_REFUSAL_REASONS.sourceMissing,
              });
              continue;
            }
            if (!this.matchesMarketplaceIdentity(entry.source, resolved)) {
              updates.push({
                name: entry.name,
                origin,
                currentSha: entry.source.sha ?? null,
                latestSha: null,
                hasUpdate: false,
                modifiedLocally,
                checkError: SKILL_REFUSAL_REASONS.conflict,
              });
              continue;
            }
            const { entry: catEntry, cacheDir, cacheHeadSha } = resolved;
            if (catEntry.sourceKind === 'external-git' && catEntry.sourceUrl !== undefined) {
              const parsedExt = parseGitSourceInput(catEntry.sourceUrl, { allowFileProtocol: this.allowFileProtocol });
              if (!parsedExt.ok) {
                updates.push({
                  name: entry.name,
                  origin,
                  currentSha: entry.source.sha ?? null,
                  latestSha: null,
                  hasUpdate: false,
                  modifiedLocally,
                  checkError: SKILL_REFUSAL_REASONS.invalidSource,
                });
                continue;
              }
              if (!isRemoteAllowed(parsedExt.value.url)) {
                updates.push({
                  name: entry.name,
                  origin,
                  currentSha: entry.source.sha ?? null,
                  latestSha: null,
                  hasUpdate: false,
                  modifiedLocally,
                  checkError: SKILL_REFUSAL_REASONS.policyBlocked,
                });
                continue;
              }
              if (catEntry.sourceSha !== undefined) {
                updates.push({
                  name: entry.name,
                  origin,
                  currentSha: entry.source.sha ?? null,
                  latestSha: catEntry.sourceSha,
                  hasUpdate:
                    entry.source.sha === undefined ||
                    catEntry.sourceSha.toLowerCase() !== entry.source.sha.toLowerCase(),
                  modifiedLocally,
                });
              } else if (catEntry.sourceRef !== undefined && !isValidGitRef(catEntry.sourceRef)) {
                updates.push({
                  name: entry.name,
                  origin,
                  currentSha: entry.source.sha ?? null,
                  latestSha: null,
                  hasUpdate: false,
                  modifiedLocally,
                  checkError: SKILL_REFUSAL_REASONS.invalidSource,
                });
              } else {
                const res = await checkRemoteHead({
                  url: parsedExt.value.url,
                  ...(catEntry.sourceRef === undefined ? {} : { ref: catEntry.sourceRef }),
                  signal: linkedSignal,
                  deps: fDeps,
                });
                updates.push({
                  name: entry.name,
                  origin,
                  currentSha: entry.source.sha ?? null,
                  latestSha: res.ok ? res.sha : null,
                  hasUpdate:
                    res.ok &&
                    (entry.source.sha === undefined || res.sha.toLowerCase() !== entry.source.sha.toLowerCase()),
                  modifiedLocally,
                  ...(res.ok ? {} : { checkError: res.reason }),
                });
              }
              continue;
            }

            // Vendored marketplace plugin: git-backed uses verified commit SHA; local folder compares on-disk hashes.
            const isGitMarket = resolved.sourceInfo.kind === 'git';
            if (isGitMarket && !isRemoteAllowed(resolved.sourceInfo.url ?? null)) {
              updates.push({
                name: entry.name,
                origin,
                currentSha: entry.source.sha ?? null,
                latestSha: null,
                hasUpdate: false,
                modifiedLocally,
                checkError: SKILL_REFUSAL_REASONS.policyBlocked,
              });
              continue;
            }
            const latestSha = isGitMarket ? (catEntry.sourceSha ?? cacheHeadSha ?? null) : null;
            let hasUpdate = false;
            let checkError: string | undefined;
            if (isGitMarket) {
              if (latestSha === null) {
                checkError = SKILL_REFUSAL_REASONS.sourceMissing;
              } else {
                hasUpdate =
                  entry.source.sha === undefined || latestSha.toLowerCase() !== entry.source.sha.toLowerCase();
              }
            } else if (cacheDir !== undefined) {
              try {
                const pluginRoot = await resolveSafeChildDir(cacheDir, catEntry.sourceSubdir ?? '');
                if (pluginRoot !== null) {
                  const candidates = await discoverSkillsInDir(pluginRoot, {
                    ...(catEntry.explicitSkillDirs === undefined
                      ? {}
                      : { explicitSkillDirs: catEntry.explicitSkillDirs }),
                    fallbackName: catEntry.name,
                  });
                  const { skills: scanned } = await this.scanCandidates(candidates, false);
                  const found = scanned.find((s) => s.name === entry.name);
                  if (found !== undefined) {
                    hasUpdate = !snapshotsEqual(
                      { hashes: found.hashes, executables: executablesFromFiles(found.files) },
                      expectedProvSnapshot,
                      this.platform,
                    );
                  } else {
                    checkError = SKILL_REFUSAL_REASONS.sourceMissing;
                  }
                } else {
                  checkError = SKILL_REFUSAL_REASONS.sourceMissing;
                }
              } catch {
                checkError = SKILL_REFUSAL_REASONS.fetchFailed;
              }
            } else {
              checkError = SKILL_REFUSAL_REASONS.sourceMissing;
            }
            updates.push({
              name: entry.name,
              origin,
              currentSha: entry.source.sha ?? null,
              latestSha,
              hasUpdate,
              modifiedLocally,
              ...(checkError === undefined ? {} : { checkError }),
            });
            continue;
          }

          // `entry.source.kind === 'local'`
          let hasUpdate = false;
          let checkError: string | undefined;
          try {
            const check = await checkWorkFolder(entry.source.path, this.workFolderRules);
            if (!check.ok) {
              checkError = SKILL_REFUSAL_REASONS.sourceMissing;
            } else {
              const candidates = await discoverSkillsInDir(check.path, { fallbackName: basename(check.path) });
              const { skills: scanned } = await this.scanCandidates(candidates, true);
              const found = scanned.find((s) => s.name === entry.name);
              if (found === undefined) {
                checkError = SKILL_REFUSAL_REASONS.sourceMissing;
              } else {
                hasUpdate = !snapshotsEqual(
                  { hashes: found.hashes, executables: executablesFromFiles(found.files) },
                  expectedProvSnapshot,
                  this.platform,
                );
              }
            }
          } catch {
            checkError = SKILL_REFUSAL_REASONS.sourceMissing;
          }
          updates.push({
            name: entry.name,
            origin,
            currentSha: null,
            latestSha: null,
            hasUpdate,
            modifiedLocally,
            ...(checkError === undefined ? {} : { checkError }),
          });
        }
        return updates;
      };

      const updates = hasRemoteChecks ? await this.withRemoteFetchSlot(runChecks) : await runChecks();

      updates.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
      return { scope, targetDir: target.targetDir, updates };
    } finally {
      fetchAbort.cleanup();
    }
  }

  /**
   * Re-fetches a managed skill from its recorded source, re-validates skills-only,
   * refuses with `reason: 'local-edits'` unless `force: true`, revalidates destination snapshot after fetch,
   * atomically swaps on disk, and returns warnings.
   */
  async update(req: UpdateSkillRequest, signal?: AbortSignal): Promise<UpdateSkillResponse> {
    if (this.disposed) {
      throw ApiError.unavailable('Skills service is shutting down.');
    }
    if (signal?.aborted) {
      throw abortedError();
    }
    this.activeMutations += 1;
    try {
      return await this.enqueue(async () => {
        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        if (!isInstallableSkillName(req.name)) {
          throw new ApiError('E_BAD_REQUEST', `Invalid skill name "${req.name}".`, SKILL_REFUSAL_REASONS.invalidSkill);
        }
        if (req.dirName !== undefined) {
          if (!isSafeFolderName(req.dirName)) {
            throw new ApiError('E_BAD_REQUEST', 'Invalid skill folder name.', SKILL_REFUSAL_REASONS.invalidSkill);
          }
          if (req.dirName !== req.name) {
            throw ApiError.conflict(
              'Managed skill folder does not match the requested skill key.',
              SKILL_REFUSAL_REASONS.conflict,
            );
          }
        }
        const target = await this.resolveTarget(req.scope, req.project);
        await assertSafeTargetDirs(target, this.workFolderRules);
        const projectIdentity =
          target.scope === 'project' && target.projectRoot !== undefined ? await dirIdentity(target.projectRoot) : null;
        if (target.scope === 'project' && projectIdentity === null) {
          throw ApiError.conflict(
            'Project folder is no longer valid. Check the source again.',
            SKILL_REFUSAL_REASONS.conflict,
          );
        }
        await this.recoverFromJournalUnlocked({ requireTargetKey: targetKey(target.scope, target.targetRoot) });
        await this.registry.assertWritable();

        const prov = await this.registry.find(target.scope, target.targetRoot, req.name);
        if (prov === null) {
          throw new ApiError(
            'E_NOT_FOUND',
            'This skill is not managed by Portato and cannot be updated automatically.',
            SKILL_REFUSAL_REASONS.notManaged,
          );
        }

        const expectedFolderName = req.dirName ?? req.name;
        const skillDir = join(target.targetDir, prov.name);
        if (
          prov.name !== expectedFolderName ||
          dirname(skillDir) !== target.targetDir ||
          basename(skillDir) !== expectedFolderName
        ) {
          throw ApiError.conflict(
            'Managed skill folder does not match the requested skill key.',
            SKILL_REFUSAL_REASONS.conflict,
          );
        }
        const existingSt = await lstatOrNull(skillDir);
        const expectedProvSnapshot = {
          hashes: prov.files,
          ...(prov.executables === undefined ? {} : { executables: prov.executables }),
        };
        let preFetchExisted = false;
        let preFetchSnapshot: SkillDirSnapshot | null = null;
        if (existingSt !== null) {
          if (existingSt.isSymbolicLink()) {
            throw new ApiError(
              'E_BAD_REQUEST',
              `Refusing to overwrite symbolic link at "${req.name}".`,
              SKILL_REFUSAL_REASONS.symlinkBlocked,
            );
          }
          preFetchExisted = true;
          const currentSnapshot = await snapshotInstalledSkillDir(skillDir, this.platform);
          preFetchSnapshot = currentSnapshot;
          const modifiedLocally =
            currentSnapshot === null || !snapshotsEqual(currentSnapshot, expectedProvSnapshot, this.platform);
          if (modifiedLocally && req.force !== true) {
            throw ApiError.conflict(
              'This skill has local edits. Confirm overwrite to replace your changes.',
              SKILL_REFUSAL_REASONS.localEdits,
            );
          }
        }

        let planSource: PlanSource;
        if (prov.source.kind === 'git') {
          planSource = { kind: 'git', input: prov.source.raw };
        } else if (prov.source.kind === 'marketplace') {
          planSource = {
            kind: 'marketplace',
            marketplace: prov.source.marketplace,
            plugin: prov.source.plugin,
          };
        } else {
          const localCheck = await checkWorkFolder(prov.source.path, this.workFolderRules);
          if (!localCheck.ok) {
            throw new ApiError(
              'E_NOT_FOUND',
              'The original local source folder is no longer available.',
              SKILL_REFUSAL_REASONS.sourceMissing,
            );
          }
          planSource = { kind: 'local', path: prov.source.path };
        }

        await mkdir(this.paths.skillsStage, { recursive: true, mode: 0o700 });
        await chmod(this.paths.skillsStage, 0o700);
        const stageName = `update-${randomUUID()}`;
        const tempStageDir = join(this.paths.skillsStage, stageName);
        this.activeStageDirs.add(stageName);
        await mkdir(tempStageDir, { recursive: true, mode: 0o700 });
        await chmod(tempStageDir, 0o700);

        try {
          const fetchAbort = this.createLinkedFetchAbort(signal);
          let outcome: StagedSourceOutcome;
          try {
            outcome = await this.stageAndScanSource(
              planSource,
              target.inspectCwd,
              tempStageDir,
              fetchAbort.controller.signal,
              prov.source.kind === 'marketplace' ? prov.source : undefined,
            );
          } catch (error) {
            if (this.disposed && signal?.aborted !== true) {
              throw ApiError.unavailable('Skills service is shutting down.');
            }
            throw error;
          } finally {
            fetchAbort.cleanup();
          }

          if (this.disposed) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          if (signal?.aborted) {
            throw abortedError();
          }

          const updatedSkill = outcome.skills.find((s) => s.name === req.name);
          if (updatedSkill === undefined) {
            throw new ApiError(
              'E_NOT_FOUND',
              `Skill "${req.name}" is no longer present in its source.`,
              SKILL_REFUSAL_REASONS.sourceMissing,
            );
          }

          if (target.scope === 'project' && target.projectRoot !== undefined) {
            await this.assertProjectUnchanged(target.projectRoot, projectIdentity);
          }
          await assertSafeTargetDirs(target, this.workFolderRules);
          await this.registry.assertWritable();

          // Revalidate destination snapshot after upstream fetch to prevent overwriting edits saved during fetch.
          const postFetchSt = await lstatOrNull(skillDir);
          if (postFetchSt !== null && postFetchSt.isSymbolicLink()) {
            throw new ApiError(
              'E_BAD_REQUEST',
              `Refusing to overwrite symbolic link at "${req.name}".`,
              SKILL_REFUSAL_REASONS.symlinkBlocked,
            );
          }
          if (!preFetchExisted) {
            if (postFetchSt !== null) {
              throw ApiError.conflict(
                'Files in this skill changed on disk while fetching the update. Please try again.',
                SKILL_REFUSAL_REASONS.localEdits,
              );
            }
          } else {
            const postFetchSnapshot = await snapshotInstalledSkillDir(skillDir, this.platform);
            if (req.force !== true) {
              if (
                postFetchSnapshot === null ||
                !snapshotsEqual(postFetchSnapshot, expectedProvSnapshot, this.platform)
              ) {
                throw ApiError.conflict(
                  'Files in this skill were modified while fetching the update. Review your changes and retry.',
                  SKILL_REFUSAL_REASONS.localEdits,
                );
              }
            } else if (
              preFetchSnapshot === null ||
              postFetchSnapshot === null ||
              !snapshotsEqual(postFetchSnapshot, preFetchSnapshot, this.platform)
            ) {
              throw ApiError.conflict(
                'Files in this skill changed on disk while fetching the update. Please try again.',
                SKILL_REFUSAL_REASONS.localEdits,
              );
            }
          }

          if (this.disposed) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          if (signal?.aborted) {
            throw abortedError();
          }
          if (target.scope === 'project' && target.projectRoot !== undefined) {
            await this.assertProjectUnchanged(target.projectRoot, projectIdentity);
          }

          const targetRootIdentity = await ensureTargetRootIdentity(target.targetRoot, target.scope === 'user');
          if (target.scope === 'project' && target.projectRoot !== undefined) {
            await this.assertProjectUnchanged(target.projectRoot, projectIdentity);
          }
          await assertSafeTargetDirs(target, this.workFolderRules);

          const previousSha =
            prov.source.kind === 'git'
              ? prov.source.sha
              : prov.source.kind === 'marketplace'
                ? (prov.source.sha ?? null)
                : null;
          const resolvedSha = outcome.resolvedSha ?? null;

          const tmpPath = join(target.targetDir, `.tmp-${updatedSkill.name}-${randomBytes(6).toString('hex')}`);
          const backupPath = preFetchExisted
            ? join(target.targetDir, `.old-${updatedSkill.name}-${randomBytes(6).toString('hex')}`)
            : undefined;
          const quarantinePath = join(
            target.targetDir,
            `.rollback-${updatedSkill.name}-${randomBytes(6).toString('hex')}`,
          );
          const expectedSnapshot = preFetchExisted
            ? req.force === true
              ? preFetchSnapshot
              : expectedProvSnapshot
            : null;
          const updatedExecutables = executablesFromFiles(updatedSkill.files);

          const txId = randomUUID();
          await this.journal.put({
            version: 1,
            txId,
            kind: 'update',
            scope: target.scope,
            targetRoot: target.targetRoot,
            targetDir: target.targetDir,
            ...(target.projectRoot === undefined ? {} : { projectRoot: target.projectRoot }),
            ...(projectIdentity === null ? {} : { projectIdentity }),
            targetRootIdentity,
            ops: [
              {
                name: updatedSkill.name,
                dest: skillDir,
                tmpPath,
                ...(backupPath === undefined ? {} : { backupPath }),
                quarantinePath,
                existedBefore: preFetchExisted,
                expectedPostHashes: updatedSkill.hashes,
                expectedPostExecutables: updatedExecutables,
              },
            ],
          });

          const verifyParents = async (): Promise<void> => {
            await this.verifySwapParents(target, projectIdentity, targetRootIdentity);
          };

          const swaps: StagedSwap[] = [];
          try {
            swaps.push(
              await stageAndSwapIn(target.targetDir, updatedSkill, {
                allowOverwrite: preFetchExisted,
                expectedSnapshot,
                tmpPath,
                ...(backupPath === undefined ? {} : { backupPath }),
                quarantinePath,
                conflictReason: SKILL_REFUSAL_REASONS.localEdits,
                conflictMessage: 'Files in this skill changed on disk before swap. Please try again.',
                platform: this.platform,
                verifyParents,
              }),
            );
            await this.registry.upsertMany([
              {
                scope: target.scope,
                targetRoot: target.targetRoot,
                name: req.name,
                source: outcome.sourceProvenanceBase,
                installedAt: prov.installedAt,
                updatedAt: this.now(),
                files: updatedSkill.hashes,
                executables: updatedExecutables,
                ...(outcome.skippedHooksOrMcp.length > 0 ? { skippedHooksOrMcp: [...outcome.skippedHooksOrMcp] } : {}),
                lastTxId: txId,
              },
            ]);
          } catch (error) {
            let parentsSafe = true;
            try {
              await verifyParents();
            } catch {
              parentsSafe = false;
            }
            let rolledBack = false;
            if (parentsSafe) {
              rolledBack = await rollbackSwaps(swaps, this.platform);
              if ((await lstatOrNull(tmpPath)) !== null) rolledBack = false;
              if (backupPath !== undefined && (await lstatOrNull(backupPath)) !== null) rolledBack = false;
              if ((await lstatOrNull(quarantinePath)) !== null) rolledBack = false;
            }
            if (rolledBack) {
              await this.journal.remove(txId).catch(() => {});
            }
            throw error;
          }
          const committed = await commitSwaps(swaps);
          if (committed) {
            await this.journal.remove(txId).catch(() => {});
          }

          return {
            name: req.name,
            previousSha,
            resolvedSha,
            warnings: buildWarnings(outcome.skippedHooksOrMcp, [updatedSkill]),
          };
        } finally {
          this.activeStageDirs.delete(stageName);
          await rm(tempStageDir, { recursive: true, force: true }).catch(() => {});
        }
      }, signal);
    } finally {
      this.activeMutations -= 1;
    }
  }

  /** Atomically removes `<targetRoot>/skills/<dirName|name>` (verified direct non-symlink skill dir) + registry entry. */
  async remove(req: RemoveSkillRequest, signal?: AbortSignal): Promise<RemoveSkillResponse> {
    if (this.disposed) {
      throw ApiError.unavailable('Skills service is shutting down.');
    }
    if (signal?.aborted) {
      throw abortedError();
    }
    this.activeMutations += 1;
    try {
      return await this.enqueue(async () => {
        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        if (!isValidSkillName(req.name)) {
          throw new ApiError('E_BAD_REQUEST', `Invalid skill name "${req.name}".`, SKILL_REFUSAL_REASONS.invalidSkill);
        }
        const folderName = req.dirName ?? req.name;
        if (!isSafeFolderName(folderName)) {
          throw new ApiError('E_BAD_REQUEST', 'Invalid skill folder name.', SKILL_REFUSAL_REASONS.invalidSkill);
        }
        const target = await this.resolveTarget(req.scope, req.project);
        await assertSafeTargetDirs(target, this.workFolderRules);
        const projectIdentity =
          target.scope === 'project' && target.projectRoot !== undefined ? await dirIdentity(target.projectRoot) : null;
        if (target.scope === 'project' && projectIdentity === null) {
          throw ApiError.conflict(
            'Project folder is no longer valid. Please refresh and try again.',
            SKILL_REFUSAL_REASONS.conflict,
          );
        }
        await this.recoverFromJournalUnlocked({ requireTargetKey: targetKey(target.scope, target.targetRoot) });

        const targetDirSt = await lstatOrNull(target.targetDir);
        if (targetDirSt === null) {
          if (folderName === req.name) {
            await this.registry.remove(target.scope, target.targetRoot, req.name).catch(() => {});
          }
          throw ApiError.notFound(`Skill "${req.name}" was not found.`);
        }

        const targetPath = join(target.targetDir, folderName);
        if (dirname(targetPath) !== target.targetDir || basename(targetPath) !== folderName) {
          throw new ApiError('E_BAD_REQUEST', 'Invalid skill path.', SKILL_REFUSAL_REASONS.invalidSkill);
        }
        const st = await lstatOrNull(targetPath);
        if (st === null) {
          if (folderName === req.name) {
            await this.registry.remove(target.scope, target.targetRoot, req.name).catch(() => {});
          }
          throw ApiError.notFound(`Skill "${req.name}" was not found.`);
        }
        if (st.isSymbolicLink() || !st.isDirectory()) {
          throw new ApiError(
            'E_BAD_REQUEST',
            `Refusing to remove non-directory or symbolic link "${folderName}".`,
            SKILL_REFUSAL_REASONS.symlinkBlocked,
          );
        }
        const validatedIdentity = await dirIdentity(targetPath);
        if (validatedIdentity === null) {
          const recheckSt = await lstatOrNull(targetPath);
          if (recheckSt === null) {
            throw ApiError.notFound(`Skill "${req.name}" was not found.`);
          }
          throw new ApiError(
            'E_BAD_REQUEST',
            `Refusing to remove non-directory or symbolic link "${folderName}".`,
            SKILL_REFUSAL_REASONS.symlinkBlocked,
          );
        }

        // Verify `<targetPath>/SKILL.md` is a regular non-symlink file whose skill name matches `req.name`.
        if (!(await hasMatchingSkillMd(targetPath, folderName, req.name))) {
          throw ApiError.conflict(
            'That skill folder changed on disk and no longer matches the selected skill.',
            SKILL_REFUSAL_REASONS.conflict,
          );
        }

        if (folderName === req.name) {
          await this.registry.assertWritable();
        }
        const wasManaged =
          folderName === req.name && (await this.registry.find(target.scope, target.targetRoot, req.name)) !== null;

        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        if (target.scope === 'project' && target.projectRoot !== undefined) {
          await this.assertProjectUnchanged(target.projectRoot, projectIdentity);
        }
        await assertSafeTargetDirs(target, this.workFolderRules, { requireTargetDir: true });
        const targetRootIdentity = await dirIdentity(target.targetRoot);
        if (targetRootIdentity === null) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Target skills root cannot be a symbolic link.',
            SKILL_REFUSAL_REASONS.symlinkBlocked,
          );
        }

        const txId = randomUUID();
        const deleting = join(target.targetDir, `.deleting-${folderName}-${randomBytes(6).toString('hex')}`);
        await this.journal.put({
          version: 1,
          txId,
          kind: 'remove',
          committed: false,
          scope: target.scope,
          targetRoot: target.targetRoot,
          targetDir: target.targetDir,
          ...(target.projectRoot === undefined ? {} : { projectRoot: target.projectRoot }),
          ...(projectIdentity === null ? {} : { projectIdentity }),
          targetRootIdentity,
          ops: [
            {
              name: req.name,
              dest: targetPath,
              backupPath: deleting,
              existedBefore: true,
              wasManaged,
            },
          ],
        });

        let moved = false;
        let registryRemoved = false;
        try {
          await rename(targetPath, deleting);
          moved = true;

          // Post-isolation verification: confirm the isolated folder still has the exact validated directory
          // identity and a regular non-symlink `SKILL.md` resolving to `req.name` before mutating registry or deleting.
          const movedIdentity = await dirIdentity(deleting);
          const isolatedValid =
            movedIdentity !== null &&
            movedIdentity === validatedIdentity &&
            (await hasMatchingSkillMd(deleting, folderName, req.name));
          if (!isolatedValid) {
            throw ApiError.conflict(
              'That skill folder changed on disk before removal. Please refresh and try again.',
              SKILL_REFUSAL_REASONS.conflict,
            );
          }

          if (wasManaged) {
            await this.registry.remove(target.scope, target.targetRoot, req.name);
            registryRemoved = true;
          }
          // Persist commit marker BEFORE starting recursive deletion so interrupted manual removals never restore partial trees.
          await this.journal.markCommitted(txId);
        } catch (error) {
          if (!registryRemoved) {
            let rolledBack = true;
            if (moved) {
              if ((await lstatOrNull(targetPath)) !== null) {
                rolledBack = false;
              } else {
                try {
                  await rename(deleting, targetPath);
                } catch {
                  rolledBack = false;
                }
              }
            }
            if (rolledBack) {
              await this.journal.remove(txId).catch(() => {});
            }
          }
          throw error;
        }
        await rm(deleting, { recursive: true, force: true });
        await this.journal.remove(txId).catch(() => {});
        return { removed: req.name };
      }, signal);
    } finally {
      this.activeMutations -= 1;
    }
  }

  async listMarketplaces(signal?: AbortSignal): Promise<MarketplacesResponse> {
    const mDeps = await this.marketplaceDeps();
    return listMarketplaces(mDeps, signal);
  }

  async addMarketplace(source: string, signal?: AbortSignal): Promise<MarketplacesResponse> {
    if (this.disposed) {
      throw ApiError.unavailable('Skills service is shutting down.');
    }
    if (signal?.aborted) {
      throw abortedError();
    }
    this.activeMutations += 1;
    try {
      return await this.enqueue(async () => {
        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        const mDeps = await this.marketplaceDeps();
        const fetchAbort = this.createLinkedFetchAbort(signal);
        try {
          await addMarketplace(source, mDeps, fetchAbort.controller.signal);
          if (this.disposed) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          return await listMarketplaces(mDeps, fetchAbort.controller.signal);
        } catch (error) {
          if (this.disposed && signal?.aborted !== true) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          throw error;
        } finally {
          fetchAbort.cleanup();
        }
      }, signal);
    } finally {
      this.activeMutations -= 1;
    }
  }

  async refreshMarketplace(name?: string, signal?: AbortSignal): Promise<MarketplacesResponse> {
    if (this.disposed) {
      throw ApiError.unavailable('Skills service is shutting down.');
    }
    if (signal?.aborted) {
      throw abortedError();
    }
    this.activeMutations += 1;
    try {
      return await this.enqueue(async () => {
        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        const mDeps = await this.marketplaceDeps();
        const fetchAbort = this.createLinkedFetchAbort(signal);
        try {
          await refreshMarketplace(name, mDeps, fetchAbort.controller.signal);
          if (this.disposed) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          return await listMarketplaces(mDeps, fetchAbort.controller.signal);
        } catch (error) {
          if (this.disposed && signal?.aborted !== true) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          throw error;
        } finally {
          fetchAbort.cleanup();
        }
      }, signal);
    } finally {
      this.activeMutations -= 1;
    }
  }

  async removeMarketplace(name: string, signal?: AbortSignal): Promise<MarketplacesResponse> {
    if (this.disposed) {
      throw ApiError.unavailable('Skills service is shutting down.');
    }
    if (signal?.aborted) {
      throw abortedError();
    }
    this.activeMutations += 1;
    try {
      return await this.enqueue(async () => {
        if (this.disposed) {
          throw ApiError.unavailable('Skills service is shutting down.');
        }
        if (signal?.aborted) {
          throw abortedError();
        }
        const mDeps = await this.marketplaceDeps();
        const fetchAbort = this.createLinkedFetchAbort(signal);
        try {
          await removeMarketplace(name, mDeps, fetchAbort.controller.signal);
          if (this.disposed) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          return await listMarketplaces(mDeps, fetchAbort.controller.signal);
        } catch (error) {
          if (this.disposed && signal?.aborted !== true) {
            throw ApiError.unavailable('Skills service is shutting down.');
          }
          throw error;
        } finally {
          fetchAbort.cleanup();
        }
      }, signal);
    } finally {
      this.activeMutations -= 1;
    }
  }

  /** Quiesces shutdown: aborts in-flight fetches, awaits active atomic swaps/rollbacks, then removes staged plans. */
  async dispose(): Promise<void> {
    this.disposed = true;
    for (const controller of this.activeFetchAborts) {
      controller.abort();
    }
    await Promise.allSettled(this.inFlightPlans);
    await this.chain.catch(() => {});
    const dirs = [...this.plans.values()].map((plan) => plan.stageDir);
    this.plans.clear();
    await Promise.all(dirs.map((dir) => rm(dir, { recursive: true, force: true }).catch(() => {})));
  }
}
