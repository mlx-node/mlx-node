/**
 * Safe git cloning (`core.symlinks=false`, `core.hooksPath=/dev/null`, shallow `--depth 1`, non-interactive SSH)
 * and symlink-free local folder staging for Portato's skills-only installer.
 */

import { chmod, lstat, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { basename, join } from 'node:path';

import { ApiError } from '../../api/errors.js';
import { checkWorkFolder, cwdError, type WorkFolderRules } from '../work-folder.js';
import { GIT_DEPS, gitEnv, resolveGit, runBin, type GitDeps, type GitRun } from '../work-git.js';
import {
  detectHooksOrMcp,
  discoverSkillsInDir,
  isFullCommitSha,
  isValidGitRef,
  lstatOrNull,
  MAX_FILE_BYTES,
  MAX_SKILL_BYTES,
  MAX_SKILL_FILES,
  normalizeRelSubdir,
  PLUGIN_DESCRIPTOR_TOP_LEVEL,
} from './scanner.js';
import { SKILL_REFUSAL_REASONS } from './types.js';

export const CLONE_TIMEOUT_MS = 90_000;
export const LS_REMOTE_TIMEOUT_MS = 20_000;
export const MAX_GIT_CHECKOUT_BYTES = 32 * 1024 * 1024;
export const MAX_GIT_CHECKOUT_FILES = 5_000;
export const MAX_GIT_TRANSFER_BYTES = 64 * 1024 * 1024;
const DEFAULT_TRANSFER_POLL_MS = 150;
const KILL_GRACE_MS = 2_000;
const MAX_COPY_DEPTH = 16;

const GIT_SAFE_BASE_SETTINGS: readonly string[] = [
  '-c',
  'core.fsmonitor=false',
  '-c',
  'color.ui=false',
  '-c',
  'core.quotePath=false',
  '-c',
  'core.symlinks=false',
  '-c',
  'core.hooksPath=/dev/null',
  '-c',
  'submodule.recurse=false',
];

export const GIT_CHECKOUT_NO_FILTER_SETTINGS: readonly string[] = [
  '-c',
  'filter.lfs.smudge=',
  '-c',
  'filter.lfs.process=',
  '-c',
  'filter.lfs.required=false',
];

export function checkoutEnv(
  baseGitEnv: Readonly<Record<string, string>>,
  platform: NodeJS.Platform,
): Record<string, string> {
  return {
    ...baseGitEnv,
    GIT_CONFIG_NOSYSTEM: '1',
    GIT_CONFIG_GLOBAL: platform === 'win32' ? 'NUL' : '/dev/null',
  };
}

export interface FetcherDeps {
  baseEnv: NodeJS.ProcessEnv;
  homeDir: string;
  loginPath: string | null;
  platform: NodeJS.Platform;
  gitDeps: GitDeps;
  /** Tests only: omit `-c protocol.file.allow=never` so local bare git fixtures can be cloned. Default false. */
  allowFileProtocol: boolean;
  cloneTimeoutMs?: number;
  lsRemoteTimeoutMs?: number;
  /** Tests only: override pre-checkout git tree byte budget. */
  maxCheckoutBytes?: number;
  /** Tests only: override pre-checkout git tree file-count budget. */
  maxCheckoutFiles?: number;
  /** Tests only: override git transfer byte quota (`stageDir` disk growth during clone/fetch). */
  maxTransferBytes?: number;
  /** Tests only: override transfer watchdog poll interval in ms (default 150ms). */
  transferPollMs?: number;
}

export function buildSafeGitSettings(allowFileProtocol: boolean): string[] {
  return allowFileProtocol
    ? [...GIT_SAFE_BASE_SETTINGS]
    : [...GIT_SAFE_BASE_SETTINGS, '-c', 'protocol.file.allow=never'];
}

export function buildSkillsGitEnv(
  deps: Pick<FetcherDeps, 'baseEnv' | 'homeDir' | 'loginPath' | 'platform'>,
): Record<string, string> {
  const env = gitEnv(deps.baseEnv, deps.homeDir, deps.loginPath, deps.platform);
  env.GIT_SSH_COMMAND = 'ssh -o BatchMode=yes';
  return env;
}

export function makeGitDeps(overrides?: Partial<GitDeps>, platform: NodeJS.Platform = process.platform): GitDeps {
  return { ...GIT_DEPS, platform, ...overrides };
}

/** True when git >= 2.23 is available on the resolved PATH. */
export async function isGitAvailable(deps: FetcherDeps): Promise<boolean> {
  const env = buildSkillsGitEnv(deps);
  return (await resolveGit(env, deps.gitDeps)) !== null;
}

function throwGitFailure(run: GitRun, fallbackMessage: string): never {
  if (run.ended === 'aborted') {
    throw new ApiError('E_BAD_REQUEST', 'Repository fetch was cancelled.', SKILL_REFUSAL_REASONS.aborted);
  }
  if (run.ended === 'timeout') {
    throw new ApiError('E_TIMEOUT', 'Fetching the repository timed out.', SKILL_REFUSAL_REASONS.fetchFailed);
  }
  throw new ApiError('E_BAD_REQUEST', fallbackMessage, SKILL_REFUSAL_REASONS.fetchFailed);
}

/** Measures total regular-file bytes under `rootDir` (never following symlinks), stopping early once `limit` is exceeded. */
async function measureDirBytes(rootDir: string, limit: number): Promise<number> {
  let total = 0;
  const walk = async (dir: string, depth: number): Promise<void> => {
    if (total > limit || depth > 64) return;
    let entries: string[];
    try {
      entries = await readdir(dir);
    } catch {
      return;
    }
    for (const name of entries) {
      if (total > limit) return;
      const full = join(dir, name);
      let st: Awaited<ReturnType<typeof lstat>>;
      try {
        st = await lstat(full);
      } catch {
        continue;
      }
      if (st.isSymbolicLink()) continue;
      if (st.isDirectory()) {
        await walk(full, depth + 1);
      } else if (st.isFile()) {
        total += st.size;
        if (total > limit) return;
      }
    }
  };
  await walk(rootDir, 0);
  return total;
}

/**
 * Runs a git write/transfer step (`clone`, `fetch`, or `checkout`) with a live disk-usage watchdog on `stageDir`.
 * Aborts the git process group immediately if staged bytes exceed `maxTransferBytes` and also verifies
 * final disk usage right after a clean exit to catch fast operations that finished between poll ticks.
 */
async function runGitWithTransferQuota(
  gitBin: string,
  args: readonly string[],
  env: Readonly<Record<string, string>>,
  stageDir: string,
  options: { timeoutMs: number; signal?: AbortSignal },
  deps: Pick<FetcherDeps, 'platform' | 'maxTransferBytes' | 'transferPollMs'>,
): Promise<GitRun> {
  const limit = deps.maxTransferBytes ?? MAX_GIT_TRANSFER_BYTES;
  const pollMs = Math.max(10, deps.transferPollMs ?? DEFAULT_TRANSFER_POLL_MS);
  const childAbort = new AbortController();
  let parentAborted = options.signal?.aborted === true;
  const onParentAbort = (): void => {
    parentAborted = true;
    childAbort.abort();
  };
  if (parentAborted) {
    childAbort.abort();
  } else if (options.signal !== undefined) {
    options.signal.addEventListener('abort', onParentAbort, { once: true });
  }

  let quotaExceeded = false;
  let polling = false;
  let finished = false;
  const checkQuota = async (): Promise<void> => {
    if (polling || finished || quotaExceeded || parentAborted) return;
    polling = true;
    try {
      const bytes = await measureDirBytes(stageDir, limit);
      if (!finished && !parentAborted && bytes > limit) {
        quotaExceeded = true;
        childAbort.abort();
      }
    } finally {
      polling = false;
    }
  };

  const timer = setInterval(() => {
    void checkQuota();
  }, pollMs);

  let run: GitRun;
  try {
    run = await runBin(
      gitBin,
      args,
      env,
      {
        timeoutMs: options.timeoutMs,
        termGraceMs: KILL_GRACE_MS,
        signal: childAbort.signal,
      },
      deps.platform,
    );
  } finally {
    finished = true;
    clearInterval(timer);
    options.signal?.removeEventListener('abort', onParentAbort);
  }

  if (quotaExceeded) {
    throw new ApiError(
      'E_PAYLOAD_TOO_LARGE',
      'Repository transfer exceeded the size limit.',
      SKILL_REFUSAL_REASONS.tooLarge,
    );
  }

  if (run.ended === 'exit' && run.code === 0) {
    const finalBytes = await measureDirBytes(stageDir, limit);
    if (finalBytes > limit) {
      throw new ApiError(
        'E_PAYLOAD_TOO_LARGE',
        'Repository transfer exceeded the size limit.',
        SKILL_REFUSAL_REASONS.tooLarge,
      );
    }
  }

  return run;
}

export interface GitTreeBudgetResult {
  entryCount: number;
  totalBytes: number;
}

function parseBlobSize(text: string): { ok: true; value: number } | { ok: false; overflow: boolean } {
  if (text.length === 0) return { ok: false, overflow: false };
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code < 0x30 || code > 0x39) return { ok: false, overflow: false };
  }
  const value = Number(text);
  if (!Number.isSafeInteger(value)) return { ok: false, overflow: true };
  return { ok: true, value };
}

function normalizeCheckoutSubdir(subdir?: string): string | undefined {
  if (subdir === undefined || subdir === '') return undefined;
  const normalized = normalizeRelSubdir(subdir, { allowDot: true });
  if (normalized === null) {
    throw new ApiError('E_BAD_REQUEST', 'Subfolder path is invalid.', SKILL_REFUSAL_REASONS.invalidSource);
  }
  return normalized === '' ? undefined : normalized;
}

/**
 * Verifies that the target git tree (or `subdir` subtree) fits within byte and file-count budgets
 * via `git ls-tree -r -l -z` BEFORE checking out any files to disk.
 */
export async function assertGitTreeWithinBudget(
  gitBin: string,
  repoDir: string,
  refOrHead: string,
  subdir: string | undefined,
  env: Readonly<Record<string, string>>,
  signal: AbortSignal | undefined,
  deps: FetcherDeps,
): Promise<GitTreeBudgetResult> {
  const normSubdir = normalizeCheckoutSubdir(subdir);
  const maxBytes = deps.maxCheckoutBytes ?? MAX_GIT_CHECKOUT_BYTES;
  const maxFiles = deps.maxCheckoutFiles ?? MAX_GIT_CHECKOUT_FILES;

  const args = [
    ...GIT_SAFE_BASE_SETTINGS,
    '-c',
    'protocol.file.allow=never',
    '--literal-pathspecs',
    '-C',
    repoDir,
    'ls-tree',
    '-r',
    '-l',
    '-z',
    refOrHead,
    ...(normSubdir === undefined ? [] : ['--', normSubdir]),
  ];
  const run = await runBin(
    gitBin,
    args,
    env,
    {
      timeoutMs: deps.cloneTimeoutMs ?? CLONE_TIMEOUT_MS,
      termGraceMs: KILL_GRACE_MS,
      ...(signal === undefined ? {} : { signal }),
    },
    deps.platform,
  );
  if (run.ended !== 'exit' || run.code !== 0) {
    throwGitFailure(run, 'Could not inspect repository tree before checkout.');
  }

  const out = run.stdout;
  if (out.length === 0) {
    return { entryCount: 0, totalBytes: 0 };
  }
  // Every `-z` record ends with NUL; missing trailing NUL indicates stdout hit the pipe cap on a massive tree.
  if (!out.endsWith('\0')) {
    throw new ApiError(
      'E_PAYLOAD_TOO_LARGE',
      'Repository is too large to stage for skill preview.',
      SKILL_REFUSAL_REASONS.tooLarge,
    );
  }

  let entryCount = 0;
  let totalBytes = 0;
  let pos = 0;
  while (pos < out.length) {
    const nulIdx = out.indexOf('\0', pos);
    if (nulIdx === -1) break;
    const record = out.slice(pos, nulIdx);
    pos = nulIdx + 1;
    if (record === '') continue;

    const tabIdx = record.indexOf('\t');
    if (tabIdx === -1) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Repository tree listing returned an unexpected format.',
        SKILL_REFUSAL_REASONS.fetchFailed,
      );
    }
    const header = record.slice(0, tabIdx);
    const sp1 = header.indexOf(' ');
    const sp2 = sp1 === -1 ? -1 : header.indexOf(' ', sp1 + 1);
    const sp3 = sp2 === -1 ? -1 : header.indexOf(' ', sp2 + 1);
    if (sp1 <= 0 || sp2 <= sp1 + 1 || sp3 <= sp2 + 1) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Repository tree listing returned an unexpected format.',
        SKILL_REFUSAL_REASONS.fetchFailed,
      );
    }
    const type = header.slice(sp1 + 1, sp2);
    const sizeStr = header.slice(sp3 + 1).trim();

    entryCount += 1;
    if (entryCount > maxFiles) {
      throw new ApiError(
        'E_PAYLOAD_TOO_LARGE',
        'Repository is too large to stage for skill preview.',
        SKILL_REFUSAL_REASONS.tooLarge,
      );
    }

    if (type === 'blob') {
      const parsedSize = parseBlobSize(sizeStr);
      if (!parsedSize.ok) {
        if (parsedSize.overflow) {
          throw new ApiError(
            'E_PAYLOAD_TOO_LARGE',
            'Repository is too large to stage for skill preview.',
            SKILL_REFUSAL_REASONS.tooLarge,
          );
        }
        throw new ApiError(
          'E_BAD_REQUEST',
          'Repository tree listing returned an unexpected blob size.',
          SKILL_REFUSAL_REASONS.fetchFailed,
        );
      }
      totalBytes += parsedSize.value;
      if (totalBytes > maxBytes) {
        throw new ApiError(
          'E_PAYLOAD_TOO_LARGE',
          'Repository is too large to stage for skill preview.',
          SKILL_REFUSAL_REASONS.tooLarge,
        );
      }
    }
  }

  return { entryCount, totalBytes };
}

export interface CloneToStageInput {
  url: string;
  ref?: string;
  /** Optional relative POSIX subdirectory to budget-check and check out exclusively. */
  subdir?: string;
  stageDir: string;
  signal?: AbortSignal;
  deps: FetcherDeps;
}

export interface CloneToStageResult {
  repoDir: string;
  sha: string;
}

/**
 * Shallow-fetches `url` (at optional `ref` — branch, tag, or full commit SHA) into `stageDir`
 * with `--no-checkout`, symlinks disabled, and hooks neutralized; verifies the tree fits within size/file
 * budgets via `ls-tree -r -l -z`; and checks out only `subdir` (when provided) or the full tree.
 */
export async function cloneToStage(input: CloneToStageInput): Promise<CloneToStageResult> {
  const { url, ref, subdir, stageDir, signal, deps } = input;
  if (signal?.aborted) {
    throw new ApiError('E_BAD_REQUEST', 'Repository fetch was cancelled.', SKILL_REFUSAL_REASONS.aborted);
  }
  if (ref !== undefined && !isValidGitRef(ref)) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid Git reference.', SKILL_REFUSAL_REASONS.invalidSource);
  }
  const normSubdir = normalizeCheckoutSubdir(subdir);
  const env = buildSkillsGitEnv(deps);
  const bin = await resolveGit(env, deps.gitDeps);
  if (bin === null) {
    throw new ApiError(
      'E_UNAVAILABLE',
      'Git 2.23 or newer is required to install skills from a repository.',
      SKILL_REFUSAL_REASONS.gitUnavailable,
    );
  }

  const settings = buildSafeGitSettings(deps.allowFileProtocol);
  const timeoutMs = deps.cloneTimeoutMs ?? CLONE_TIMEOUT_MS;
  const runSafe = (args: readonly string[], cwd?: string): Promise<GitRun> =>
    runBin(
      bin,
      [...settings, ...args],
      env,
      {
        timeoutMs,
        termGraceMs: KILL_GRACE_MS,
        ...(cwd === undefined ? {} : { cwd }),
        ...(signal === undefined ? {} : { signal }),
      },
      deps.platform,
    );
  const runTransfer = (args: readonly string[]): Promise<GitRun> =>
    runGitWithTransferQuota(
      bin,
      [...settings, ...args],
      env,
      stageDir,
      { timeoutMs, ...(signal === undefined ? {} : { signal }) },
      deps,
    );
  const runCheckout = (args: readonly string[]): Promise<GitRun> =>
    runGitWithTransferQuota(
      bin,
      [...GIT_SAFE_BASE_SETTINGS, ...GIT_CHECKOUT_NO_FILTER_SETTINGS, '-c', 'protocol.file.allow=never', ...args],
      checkoutEnv(env, deps.platform),
      stageDir,
      { timeoutMs, ...(signal === undefined ? {} : { signal }) },
      deps,
    );

  const fetchByInit = async (targetRef: string): Promise<void> => {
    await rm(stageDir, { recursive: true, force: true });
    await mkdir(stageDir, { recursive: true, mode: 0o700 });
    await chmod(stageDir, 0o700);

    const initRun = await runSafe(['init', '--quiet', '--', stageDir]);
    if (initRun.ended !== 'exit' || initRun.code !== 0) {
      throwGitFailure(initRun, 'Could not initialize temporary git staging folder.');
    }
    const remoteRun = await runSafe(['-C', stageDir, 'remote', 'add', 'origin', '--', url]);
    if (remoteRun.ended !== 'exit' || remoteRun.code !== 0) {
      throwGitFailure(remoteRun, 'Could not configure git remote for repository.');
    }
    const fetchRun = await runTransfer(['-C', stageDir, 'fetch', '--quiet', '--depth', '1', '--', 'origin', targetRef]);
    if (fetchRun.ended !== 'exit' || fetchRun.code !== 0) {
      throwGitFailure(
        fetchRun,
        'Could not fetch the requested ref or commit from the repository. Check the URL, ref, and access permissions.',
      );
    }
  };

  let targetCommitRef = 'HEAD';
  if (ref === undefined) {
    const cloneRun = await runTransfer([
      'clone',
      '--quiet',
      '--depth',
      '1',
      '--single-branch',
      '--no-checkout',
      '--',
      url,
      stageDir,
    ]);
    if (cloneRun.ended !== 'exit' || cloneRun.code !== 0) {
      throwGitFailure(cloneRun, 'Could not fetch the repository. Check the URL and access permissions.');
    }
    await chmod(stageDir, 0o700);
  } else if (isFullCommitSha(ref)) {
    await fetchByInit(ref);
    targetCommitRef = 'FETCH_HEAD';
  } else {
    const cloneRun = await runTransfer([
      'clone',
      '--quiet',
      '--depth',
      '1',
      '--branch',
      ref,
      '--single-branch',
      '--no-checkout',
      '--',
      url,
      stageDir,
    ]);
    if (cloneRun.ended === 'aborted' || cloneRun.ended === 'timeout') {
      throwGitFailure(cloneRun, 'Could not fetch the repository.');
    }
    if (cloneRun.ended !== 'exit' || cloneRun.code !== 0) {
      // Fallback for non-branch refs (e.g. refs/tags/... or custom refs).
      await fetchByInit(ref);
      targetCommitRef = 'FETCH_HEAD';
    } else {
      await chmod(stageDir, 0o700);
    }
  }

  const headRun = await runSafe(['-C', stageDir, 'rev-parse', '--verify', `${targetCommitRef}^{commit}`]);
  if (headRun.ended !== 'exit' || headRun.code !== 0) {
    throwGitFailure(headRun, 'Could not resolve the repository commit SHA.');
  }
  const sha = headRun.stdout.trim();
  if (!isFullCommitSha(sha)) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Repository returned an unexpected commit SHA.',
      SKILL_REFUSAL_REASONS.fetchFailed,
    );
  }
  const resolvedSha = sha.toLowerCase();

  // Enforce pre-checkout tree byte & file-count budgets BEFORE materializing any files on disk.
  const treeStats = await assertGitTreeWithinBudget(bin, stageDir, resolvedSha, normSubdir, env, signal, deps);

  if (normSubdir !== undefined) {
    if (treeStats.entryCount > 0) {
      const checkoutRun = await runCheckout([
        '--literal-pathspecs',
        '-C',
        stageDir,
        'checkout',
        '--quiet',
        resolvedSha,
        '--',
        normSubdir,
      ]);
      if (checkoutRun.ended !== 'exit' || checkoutRun.code !== 0) {
        throwGitFailure(checkoutRun, 'Could not check out requested repository subfolder.');
      }
    }
  } else {
    const checkoutRun = await runCheckout(['-C', stageDir, 'checkout', '--quiet', '--detach', resolvedSha]);
    if (checkoutRun.ended !== 'exit' || checkoutRun.code !== 0) {
      throwGitFailure(checkoutRun, 'Could not check out fetched commit.');
    }
  }

  return { repoDir: stageDir, sha: resolvedSha };
}

/**
 * Resolves the verified `HEAD` commit SHA of a local git repository using `git -C repoDir rev-parse --verify HEAD^{commit}`.
 * Fails closed when `repoDir` is missing, a symlink, not a git repo, or git is unavailable.
 */
export async function readLocalRepoHeadSha(
  input: { repoDir: string; signal?: AbortSignal },
  deps: FetcherDeps,
): Promise<string> {
  const { repoDir, signal } = input;
  if (signal?.aborted) {
    throw new ApiError('E_BAD_REQUEST', 'Repository fetch was cancelled.', SKILL_REFUSAL_REASONS.aborted);
  }
  const repoSt = await lstatOrNull(repoDir);
  if (repoSt === null) {
    throw new ApiError(
      'E_NOT_FOUND',
      'Marketplace cache repository is not available locally.',
      SKILL_REFUSAL_REASONS.sourceMissing,
    );
  }
  if (repoSt.isSymbolicLink() || !repoSt.isDirectory()) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Marketplace cache repository cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }
  const gitDirSt = await lstatOrNull(join(repoDir, '.git'));
  if (gitDirSt !== null && gitDirSt.isSymbolicLink()) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Marketplace cache git metadata cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }

  const env = buildSkillsGitEnv(deps);
  const bin = await resolveGit(env, deps.gitDeps);
  if (bin === null) {
    throw new ApiError(
      'E_UNAVAILABLE',
      'Git 2.23 or newer is required to verify a marketplace git repository.',
      SKILL_REFUSAL_REASONS.gitUnavailable,
    );
  }

  const run = await runBin(
    bin,
    [
      ...GIT_SAFE_BASE_SETTINGS,
      '-c',
      'protocol.file.allow=never',
      '-C',
      repoDir,
      'rev-parse',
      '--verify',
      'HEAD^{commit}',
    ],
    env,
    {
      timeoutMs: deps.cloneTimeoutMs ?? CLONE_TIMEOUT_MS,
      termGraceMs: KILL_GRACE_MS,
      ...(signal === undefined ? {} : { signal }),
    },
    deps.platform,
  );
  if (run.ended !== 'exit' || run.code !== 0) {
    throwGitFailure(run, 'Marketplace cache is not a valid git repository. Refresh the marketplace and try again.');
  }
  const sha = run.stdout.trim();
  if (!isFullCommitSha(sha)) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Marketplace cache returned an unexpected commit SHA.',
      SKILL_REFUSAL_REASONS.fetchFailed,
    );
  }
  return sha.toLowerCase();
}

/**
 * Extracts an exact commit `sha` from a local git repository (`repoDir`) into `stageDir` by fetching only
 * from the immutable git object database (never reading dirty working-tree files in `repoDir`).
 * Verifies both commit existence in `repoDir` and `rev-parse HEAD === sha.toLowerCase()` after checkout.
 */
export async function stageGitCommitFromLocalRepo(
  input: { repoDir: string; sha: string; subdir?: string; stageDir: string; signal?: AbortSignal },
  deps: FetcherDeps,
): Promise<CloneToStageResult> {
  const { repoDir, sha, subdir, stageDir, signal } = input;
  if (signal?.aborted) {
    throw new ApiError('E_BAD_REQUEST', 'Repository fetch was cancelled.', SKILL_REFUSAL_REASONS.aborted);
  }
  if (!isFullCommitSha(sha)) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid commit SHA.', SKILL_REFUSAL_REASONS.invalidSource);
  }
  const normSubdir = normalizeCheckoutSubdir(subdir);
  const wantedSha = sha.toLowerCase();

  const repoSt = await lstatOrNull(repoDir);
  if (repoSt === null) {
    throw new ApiError(
      'E_NOT_FOUND',
      'Marketplace cache repository is not available locally.',
      SKILL_REFUSAL_REASONS.sourceMissing,
    );
  }
  if (repoSt.isSymbolicLink() || !repoSt.isDirectory()) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Marketplace cache repository cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }
  const gitDirSt = await lstatOrNull(join(repoDir, '.git'));
  if (gitDirSt !== null && gitDirSt.isSymbolicLink()) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Marketplace cache git metadata cannot be a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }

  const env = buildSkillsGitEnv(deps);
  const bin = await resolveGit(env, deps.gitDeps);
  if (bin === null) {
    throw new ApiError(
      'E_UNAVAILABLE',
      'Git 2.23 or newer is required to install skills from a git marketplace.',
      SKILL_REFUSAL_REASONS.gitUnavailable,
    );
  }

  const timeoutMs = deps.cloneTimeoutMs ?? CLONE_TIMEOUT_MS;
  const runGit = (extraSettings: readonly string[], args: readonly string[]): Promise<GitRun> =>
    runBin(
      bin,
      [...GIT_SAFE_BASE_SETTINGS, ...extraSettings, ...args],
      env,
      {
        timeoutMs,
        termGraceMs: KILL_GRACE_MS,
        ...(signal === undefined ? {} : { signal }),
      },
      deps.platform,
    );

  // Verify the local repo actually contains the requested commit object.
  const verifyRun = await runGit(
    ['-c', 'protocol.file.allow=never'],
    ['-C', repoDir, 'rev-parse', '--verify', `${wantedSha}^{commit}`],
  );
  if (verifyRun.ended === 'aborted' || verifyRun.ended === 'timeout') {
    throwGitFailure(verifyRun, 'Could not verify the requested plugin commit in the marketplace cache.');
  }
  if (verifyRun.ended !== 'exit' || verifyRun.code !== 0 || verifyRun.stdout.trim().toLowerCase() !== wantedSha) {
    throw new ApiError(
      'E_NOT_FOUND',
      'The requested plugin commit is not present in the local marketplace cache. Refresh the marketplace and try again.',
      SKILL_REFUSAL_REASONS.sourceMissing,
    );
  }

  await rm(stageDir, { recursive: true, force: true });
  await mkdir(stageDir, { recursive: true, mode: 0o700 });
  await chmod(stageDir, 0o700);

  const initRun = await runGit(['-c', 'protocol.file.allow=never'], ['init', '--quiet', '--', stageDir]);
  if (initRun.ended !== 'exit' || initRun.code !== 0) {
    throwGitFailure(initRun, 'Could not initialize temporary git staging folder.');
  }

  const fetchRun = await runGitWithTransferQuota(
    bin,
    [
      ...GIT_SAFE_BASE_SETTINGS,
      '-c',
      'protocol.file.allow=always',
      '-C',
      stageDir,
      'fetch',
      '--quiet',
      '--depth',
      '1',
      '--',
      repoDir,
      wantedSha,
    ],
    env,
    stageDir,
    { timeoutMs, ...(signal === undefined ? {} : { signal }) },
    deps,
  );
  if (fetchRun.ended !== 'exit' || fetchRun.code !== 0) {
    throwGitFailure(fetchRun, 'Could not extract the requested plugin commit from the marketplace cache.');
  }

  const fetchHeadRun = await runGit(
    ['-c', 'protocol.file.allow=never'],
    ['-C', stageDir, 'rev-parse', '--verify', 'FETCH_HEAD^{commit}'],
  );
  if (fetchHeadRun.ended !== 'exit' || fetchHeadRun.code !== 0) {
    throwGitFailure(fetchHeadRun, 'Could not verify the extracted plugin commit SHA.');
  }
  const fetchedSha = fetchHeadRun.stdout.trim().toLowerCase();
  if (fetchedSha !== wantedSha) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Extracted plugin commit did not match the expected commit SHA.',
      SKILL_REFUSAL_REASONS.fetchFailed,
    );
  }

  // Enforce pre-checkout tree byte & file-count budgets BEFORE materializing any files on disk.
  const treeStats = await assertGitTreeWithinBudget(bin, stageDir, wantedSha, normSubdir, env, signal, deps);

  const runCheckout = (args: readonly string[]): Promise<GitRun> =>
    runGitWithTransferQuota(
      bin,
      [...GIT_SAFE_BASE_SETTINGS, ...GIT_CHECKOUT_NO_FILTER_SETTINGS, '-c', 'protocol.file.allow=never', ...args],
      checkoutEnv(env, deps.platform),
      stageDir,
      { timeoutMs, ...(signal === undefined ? {} : { signal }) },
      deps,
    );

  if (normSubdir !== undefined) {
    if (treeStats.entryCount > 0) {
      const checkoutRun = await runCheckout([
        '--literal-pathspecs',
        '-C',
        stageDir,
        'checkout',
        '--quiet',
        wantedSha,
        '--',
        normSubdir,
      ]);
      if (checkoutRun.ended !== 'exit' || checkoutRun.code !== 0) {
        throwGitFailure(checkoutRun, 'Could not check out the requested plugin commit.');
      }
    }
  } else {
    const checkoutRun = await runCheckout(['-C', stageDir, 'checkout', '--quiet', '--detach', wantedSha]);
    if (checkoutRun.ended !== 'exit' || checkoutRun.code !== 0) {
      throwGitFailure(checkoutRun, 'Could not check out the requested plugin commit.');
    }

    const headRun = await runGit(['-c', 'protocol.file.allow=never'], ['-C', stageDir, 'rev-parse', 'HEAD']);
    if (headRun.ended !== 'exit' || headRun.code !== 0) {
      throwGitFailure(headRun, 'Could not verify the extracted plugin commit SHA.');
    }
    const actualSha = headRun.stdout.trim().toLowerCase();
    if (actualSha !== wantedSha) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Extracted plugin commit did not match the expected commit SHA.',
        SKILL_REFUSAL_REASONS.fetchFailed,
      );
    }
  }

  return { repoDir: stageDir, sha: wantedSha };
}

export type CheckRemoteHeadResult =
  | { ok: true; sha: string }
  | { ok: false; reason: 'git-unavailable' | 'fetch-failed' | 'aborted' };

/**
 * Queries the remote repository's current SHA for `ref` (or `HEAD`) via `git ls-remote` without cloning.
 */
export async function checkRemoteHead(input: {
  url: string;
  ref?: string;
  signal?: AbortSignal;
  deps: FetcherDeps;
}): Promise<CheckRemoteHeadResult> {
  const { url, ref, signal, deps } = input;
  if (signal?.aborted) return { ok: false, reason: 'aborted' };
  if (ref !== undefined && !isValidGitRef(ref)) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid Git reference.', SKILL_REFUSAL_REASONS.invalidSource);
  }
  if (ref !== undefined && isFullCommitSha(ref)) {
    return { ok: true, sha: ref.toLowerCase() };
  }
  const env = buildSkillsGitEnv(deps);
  const bin = await resolveGit(env, deps.gitDeps);
  if (bin === null) return { ok: false, reason: 'git-unavailable' };

  const settings = buildSafeGitSettings(deps.allowFileProtocol);
  const patterns = ref === undefined ? ['HEAD'] : [`refs/heads/${ref}`, `refs/tags/${ref}`, `refs/tags/${ref}^{}`, ref];

  const run = await runBin(
    bin,
    [...settings, 'ls-remote', '--', url, ...patterns],
    env,
    {
      timeoutMs: deps.lsRemoteTimeoutMs ?? LS_REMOTE_TIMEOUT_MS,
      termGraceMs: KILL_GRACE_MS,
      ...(signal === undefined ? {} : { signal }),
    },
    deps.platform,
  );
  if (run.ended === 'aborted') return { ok: false, reason: 'aborted' };
  if (run.ended !== 'exit' || run.code !== 0) return { ok: false, reason: 'fetch-failed' };

  const rows: Array<{ sha: string; refName: string }> = [];
  for (const line of run.stdout.split('\n')) {
    const trimmed = line.trim();
    if (trimmed === '') continue;
    const tab = trimmed.indexOf('\t');
    if (tab === -1) continue;
    const sha = trimmed.slice(0, tab).trim();
    const refName = trimmed.slice(tab + 1).trim();
    if (isFullCommitSha(sha) && refName !== '') {
      rows.push({ sha: sha.toLowerCase(), refName });
    }
  }
  if (rows.length === 0) return { ok: false, reason: 'fetch-failed' };

  if (ref === undefined) {
    const head = rows.find((r) => r.refName === 'HEAD') ?? rows[0]!;
    return { ok: true, sha: head.sha };
  }

  const preferred =
    rows.find((r) => r.refName === `refs/heads/${ref}`) ??
    rows.find((r) => r.refName === `refs/tags/${ref}^{}`) ??
    rows.find((r) => r.refName === `refs/tags/${ref}`) ??
    rows.find((r) => r.refName === ref) ??
    rows[0]!;
  return { ok: true, sha: preferred.sha };
}

/**
 * Recursively copies a single skill directory into `destDir` using `lstat` on every entry.
 * Rejects symlinks, FIFOs/sockets/devices, and enforces per-file, per-skill, and file-count caps.
 */
export async function copySkillTreeSafe(input: {
  sourceDir: string;
  destDir: string;
  ignoreRootGit?: boolean;
  skipPluginDescriptors?: boolean;
}): Promise<void> {
  const { sourceDir, destDir, ignoreRootGit, skipPluginDescriptors } = input;
  const rootSt = await lstatOrNull(sourceDir);
  if (rootSt === null || rootSt.isSymbolicLink() || !rootSt.isDirectory()) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Skill folder is missing or is a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }

  await mkdir(destDir, { recursive: true, mode: 0o700 });
  await chmod(destDir, 0o700);

  let fileCount = 0;
  let totalBytes = 0;

  const walk = async (src: string, dst: string, depth: number): Promise<void> => {
    if (depth > MAX_COPY_DEPTH) {
      throw new ApiError('E_BAD_REQUEST', 'Skill directory nesting is too deep.', SKILL_REFUSAL_REASONS.tooLarge);
    }
    const entries = (await readdir(src)).sort();
    for (const name of entries) {
      if (name === '.DS_Store') continue;
      if (depth === 0 && name === '.git' && ignoreRootGit === true) continue;
      if (depth === 0 && skipPluginDescriptors === true && PLUGIN_DESCRIPTOR_TOP_LEVEL.has(name)) continue;
      if (name === '' || name === '.' || name === '..' || name.includes('/') || name.includes('\\')) {
        throw new ApiError('E_BAD_REQUEST', 'Skill contains an unsafe file name.', SKILL_REFUSAL_REASONS.invalidSkill);
      }
      const srcPath = join(src, name);
      const dstPath = join(dst, name);
      const st = await lstat(srcPath);
      if (st.isSymbolicLink()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Skills cannot contain symbolic links.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      if (st.isDirectory()) {
        await mkdir(dstPath, { mode: 0o700 });
        await chmod(dstPath, 0o700);
        await walk(srcPath, dstPath, depth + 1);
        continue;
      }
      if (!st.isFile()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Skills cannot contain special files.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      fileCount += 1;
      if (fileCount > MAX_SKILL_FILES) {
        throw new ApiError(
          'E_BAD_REQUEST',
          `Skill exceeds the maximum of ${MAX_SKILL_FILES} files.`,
          SKILL_REFUSAL_REASONS.tooLarge,
        );
      }
      if (st.size > MAX_FILE_BYTES) {
        throw new ApiError(
          'E_BAD_REQUEST',
          `File "${name}" exceeds the ${Math.round(MAX_FILE_BYTES / 1024)} KiB file size limit.`,
          SKILL_REFUSAL_REASONS.tooLarge,
        );
      }
      if (totalBytes + st.size > MAX_SKILL_BYTES) {
        throw new ApiError(
          'E_BAD_REQUEST',
          `Skill exceeds the ${Math.round(MAX_SKILL_BYTES / (1024 * 1024))} MiB total size limit.`,
          SKILL_REFUSAL_REASONS.tooLarge,
        );
      }
      const data = await readFile(srcPath);
      if (data.length > MAX_FILE_BYTES || totalBytes + data.length > MAX_SKILL_BYTES) {
        throw new ApiError('E_BAD_REQUEST', 'Skill exceeds size limits.', SKILL_REFUSAL_REASONS.tooLarge);
      }
      totalBytes += data.length;
      const mode = process.platform !== 'win32' && (st.mode & 0o100) !== 0 ? 0o700 : 0o600;
      await writeFile(dstPath, data, { mode, flag: 'wx' });
      await chmod(dstPath, mode);
    }
  };

  await walk(sourceDir, destDir, 0);
}

export interface StagedLocalResult {
  realSourcePath: string;
  skippedHooksOrMcp: string[];
  rootFallbackName: string;
  explicitStagedDirs?: string[];
}

/**
 * Stages candidate skill directories from a local directory (`sourceRoot`) into `stageDir`
 * without copying hooks, `.mcp.json`, or unrelated repo directories (e.g. `node_modules`).
 * Rejects symlinks, FIFOs, and oversized files inside every candidate skill directory.
 */
export async function stageSkillSourceDir(input: {
  sourceRoot: string;
  stageDir: string;
  explicitSkillDirs?: readonly string[];
  ignoreRootGit?: boolean;
}): Promise<StagedLocalResult> {
  const { sourceRoot, stageDir, explicitSkillDirs, ignoreRootGit } = input;
  const skippedHooksOrMcp = await detectHooksOrMcp(sourceRoot);
  const rootFallbackName = basename(sourceRoot);
  const candidates = await discoverSkillsInDir(sourceRoot, {
    ...(explicitSkillDirs === undefined ? {} : { explicitSkillDirs }),
    fallbackName: rootFallbackName,
  });

  await mkdir(stageDir, { recursive: true, mode: 0o700 });
  await chmod(stageDir, 0o700);

  const explicitStagedDirs: string[] = [];
  for (const candidate of candidates) {
    if (candidate.isRootSkill) {
      await copySkillTreeSafe({
        sourceDir: candidate.dir,
        destDir: stageDir,
        ignoreRootGit: ignoreRootGit ?? true,
        skipPluginDescriptors: true,
      });
    } else {
      const dest = join(stageDir, ...candidate.relDir.split('/'));
      await copySkillTreeSafe({
        sourceDir: candidate.dir,
        destDir: dest,
        ignoreRootGit: false,
      });
      if (explicitSkillDirs !== undefined) explicitStagedDirs.push(candidate.relDir);
    }
  }

  return {
    realSourcePath: sourceRoot,
    skippedHooksOrMcp,
    rootFallbackName,
    ...(explicitSkillDirs === undefined ? {} : { explicitStagedDirs }),
  };
}

/**
 * Validates a user-chosen local folder against `WorkFolderRules` (rejecting `/`, `$HOME`, `~/.mlx-node`,
 * `~/.mlx-agent`, Keychains) and stages its candidate skill directories into `stageDir`.
 */
export async function stageLocalFolder(input: {
  sourcePath: string;
  stageDir: string;
  rules: WorkFolderRules;
}): Promise<StagedLocalResult> {
  const check = await checkWorkFolder(input.sourcePath, input.rules);
  if (!check.ok) throw cwdError(check.problem);
  return stageSkillSourceDir({
    sourceRoot: check.path,
    stageDir: input.stageDir,
    ignoreRootGit: true,
  });
}
