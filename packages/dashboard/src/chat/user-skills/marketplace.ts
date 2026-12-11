/**
 * Wraps `mlx-agent` CLI inspection and marketplace commands (`GROK_HOME = agentHome`, `loginPath`, no shell)
 * and parses `.grok-plugin/marketplace.json`, `.claude-plugin/marketplace.json`, and `plugin-index.json`
 * directly from the marketplace cache so both standard and Anthropic `"source": "./" + skills: [...]` layouts work.
 *
 * Never edits `~/.mlx-agent/config.toml` directly.
 */

import { readdir, readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { ApiError } from '../../api/errors.js';
import { CLAUDE_CODE_OFF_ENV, workInherited } from '../agent/env.js';
import { withLoginPath } from '../agent/login-path.js';
import { runBin, type GitRun } from '../work-git.js';
import { parseToml } from './policy-toml.js';
import {
  detectHooksOrMcp,
  discoverSkillsInDir,
  isFullCommitSha,
  isValidGitRef,
  lstatOrNull,
  MAX_FILE_BYTES,
  normalizeGitUrlForPolicy,
  normalizeRelSubdir,
  parseGitSourceInput,
  resolveSafeChildDir,
} from './scanner.js';
import {
  SKILL_REFUSAL_REASONS,
  type MarketplaceCatalogEntry,
  type MarketplaceSourceInfo,
  type MarketplacesResponse,
  type SkillPolicyInfo,
} from './types.js';

const INSPECT_TIMEOUT_MS = 15_000;
const MARKETPLACE_LIST_TIMEOUT_MS = 15_000;
const MARKETPLACE_MUTATE_TIMEOUT_MS = 60_000;
const KILL_GRACE_MS = 2_000;

export interface AgentLaunchLike {
  command: string;
  args: readonly string[];
  env?: Readonly<Record<string, string>>;
  source: string;
  tag: string | null;
}

export interface AgentResolutionLike {
  launch: AgentLaunchLike | { failure: 'agent-missing' | 'agent-too-old' };
  source: string;
  tag: string | null;
}

export type AgentCliRunner = (
  args: readonly string[],
  opts: { cwd?: string; signal?: AbortSignal; timeoutMs: number; claudeCode?: boolean },
) => Promise<GitRun>;

export interface MarketplaceDeps {
  agentHome: string;
  homeDir: string;
  baseEnv: NodeJS.ProcessEnv;
  loginPath: string | null;
  platform: NodeJS.Platform;
  resolveAgent: () => AgentResolutionLike;
  claudeCode: boolean;
  /** Tests only: override `mlx-agent` CLI invocation. */
  runAgent?: AgentCliRunner;
  /** Tests only: override system policy directory (default `/etc/grok` on POSIX). */
  systemConfigDir?: string;
  /** Tests only: override Claude `managed-settings.json` path (`null` disables host default fallback). */
  claudeManagedSettingsPath?: string | null;
  /** Tests only: allow `file://` URLs in local policy allowlist entries when testing bare git fixtures. */
  allowFileProtocol?: boolean;
}

export interface RemotePolicy {
  lockdownSources: string[];
  allowlist: string[];
  /** Independent allowlist layers evaluated with strictest-wins intersection. */
  allowlistLayers?: string[][];
  requireSha: boolean;
}

export interface LocalPolicyLayersResult {
  lockdownSources: string[];
  allowlistLayers: string[][];
  requireSha: boolean;
}

export interface InspectSkill {
  name: string;
  description: string;
  sourceType: string;
  sourcePath: string;
  pluginName?: string;
  userInvocable: boolean;
  vendor?: string;
  compatibilityStatus?: string;
  disabled: boolean;
  shadowedBy?: string;
  collidesWith?: string;
  invocableAs?: string;
}

export interface InspectReport {
  projectTrusted: boolean | null;
  skills: InspectSkill[];
  permissions: {
    marketplaceAllowlist: string[];
    marketplaceLockdownSources: string[];
    managedMarketplaces: string[];
    managedSettingsPath?: string;
  };
  requireSha: boolean;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasControlOrNull(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

/** Builds a clean spawn environment for `mlx-agent` CLI commands (`GROK_HOME = agentHome`, `loginPath`). */
export function buildAgentCliEnv(deps: MarketplaceDeps, claudeCodeOverride?: boolean): Record<string, string> {
  const env = workInherited(withLoginPath(deps.baseEnv, deps.loginPath), deps.platform);
  env.HOME = deps.homeDir;
  env.GROK_HOME = deps.agentHome;
  env.GIT_TERMINAL_PROMPT = '0';
  env.GIT_SSH_COMMAND = 'ssh -o BatchMode=yes';
  env.DISABLE_TELEMETRY = '1';
  env.GROK_TELEMETRY_ENABLED = 'false';
  env.GROK_TELEMETRY_TRACE_UPLOAD = 'false';
  const useClaude = claudeCodeOverride ?? deps.claudeCode;
  if (!useClaude) {
    Object.assign(env, CLAUDE_CODE_OFF_ENV);
  }
  return env;
}

function resolveAgentCliCommand(
  resolution: AgentResolutionLike,
): { command: string; env?: Readonly<Record<string, string>> } | null {
  if ('failure' in resolution.launch) return null;
  const launch = resolution.launch;
  // Test ACP harnesses pass `node fake-agent.mjs <scenario>`, which cannot answer CLI subcommands like `inspect`.
  if (launch.source === 'test' && launch.args.length > 0 && launch.args[0] !== 'acp') {
    return null;
  }
  return {
    command: launch.command,
    ...(launch.env === undefined ? {} : { env: launch.env }),
  };
}

async function runAgentCli(
  deps: MarketplaceDeps,
  args: readonly string[],
  opts: { cwd?: string; signal?: AbortSignal; timeoutMs: number; claudeCode?: boolean },
): Promise<GitRun | null> {
  if (deps.runAgent !== undefined) {
    return deps.runAgent(args, opts);
  }
  const resolved = resolveAgentCliCommand(deps.resolveAgent());
  if (resolved === null) return null;
  const env = buildAgentCliEnv(deps, opts.claudeCode);
  if (resolved.env !== undefined) Object.assign(env, resolved.env);
  return runBin(
    resolved.command,
    args,
    env,
    {
      timeoutMs: opts.timeoutMs,
      termGraceMs: KILL_GRACE_MS,
      ...(opts.cwd === undefined ? {} : { cwd: opts.cwd }),
      ...(opts.signal === undefined ? {} : { signal: opts.signal }),
    },
    deps.platform,
  );
}

const MAX_POLICY_FILE_BYTES = MAX_FILE_BYTES * 8;
const REQUIRE_SHA_TRUTHY: ReadonlySet<string> = new Set(['1', 'true', 'on', 'yes', 'enabled']);

function defaultSystemConfigDir(platform: NodeJS.Platform): string | undefined {
  return platform !== 'win32' ? '/etc/grok' : undefined;
}

function defaultClaudeManagedSettingsPath(platform: NodeJS.Platform): string | null {
  if (platform === 'darwin') return '/Library/Application Support/ClaudeCode/managed-settings.json';
  if (platform === 'linux') return '/etc/claude-code/managed-settings.json';
  return null;
}

type ReadPolicyFileResult =
  | { present: false }
  | { present: true; ok: true; text: string }
  | { present: true; ok: false };

async function readPolicyFileText(filePath: string): Promise<ReadPolicyFileResult> {
  let st: Awaited<ReturnType<typeof stat>>;
  try {
    st = await stat(filePath);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ENOENT' || code === 'ENOTDIR') {
      // Fail closed if a dangling symbolic link exists at the policy path itself.
      const linkSt = await lstatOrNull(filePath);
      if (linkSt !== null) return { present: true, ok: false };
      return { present: false };
    }
    return { present: true, ok: false };
  }
  if (!st.isFile() || st.size > MAX_POLICY_FILE_BYTES) {
    return { present: true, ok: false };
  }
  try {
    const text = await readFile(filePath, 'utf8');
    return { present: true, ok: true, text };
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ENOENT' || code === 'ENOTDIR') {
      const linkSt = await lstatOrNull(filePath);
      if (linkSt !== null) return { present: true, ok: false };
      return { present: false };
    }
    return { present: true, ok: false };
  }
}

function deepEqualPolicyValue(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) {
      if (!deepEqualPolicyValue(a[i], b[i])) return false;
    }
    return true;
  }
  if (isPlainObject(a) && isPlainObject(b)) {
    const keysA = Object.keys(a).sort();
    const keysB = Object.keys(b).sort();
    if (keysA.length !== keysB.length) return false;
    for (let i = 0; i < keysA.length; i += 1) {
      const k = keysA[i]!;
      if (k !== keysB[i] || !deepEqualPolicyValue(a[k], b[k])) return false;
    }
    return true;
  }
  return false;
}

function extractRequireShaFromData(data: Record<string, unknown>): { ok: true; requireSha: boolean } | { ok: false } {
  if (!Object.hasOwn(data, 'marketplace') || data.marketplace === undefined) {
    return { ok: true, requireSha: false };
  }
  if (!isPlainObject(data.marketplace)) {
    return { ok: false };
  }
  const snake = Object.hasOwn(data.marketplace, 'require_sha') ? data.marketplace.require_sha : undefined;
  const camel = Object.hasOwn(data.marketplace, 'requireSha') ? data.marketplace.requireSha : undefined;
  if (snake !== undefined && typeof snake !== 'boolean') return { ok: false };
  if (camel !== undefined && typeof camel !== 'boolean') return { ok: false };
  return { ok: true, requireSha: snake === true || camel === true };
}

/**
 * Parses TOML using our zero-regex parser and inspects ONLY `marketplace.require_sha` / `marketplace.requireSha`
 * (supporting `[marketplace]`, dotted `marketplace.require_sha = true`, inline `marketplace = { require_sha = true }`,
 * and quoted keys). Fails closed (`true`) on invalid TOML syntax or non-boolean `require_sha` values.
 */
export function parseRequireShaFromToml(text: string): boolean {
  const parsed = parseToml(text);
  if (!parsed.ok) return true;
  const extracted = extractRequireShaFromData(parsed.data);
  return !extracted.ok || extracted.requireSha;
}

function parseRequireShaFromOverlay(raw: string): boolean {
  try {
    const jsonParsed: unknown = JSON.parse(raw);
    if (!isPlainObject(jsonParsed)) return true;
    const extracted = extractRequireShaFromData(jsonParsed);
    return !extracted.ok || extracted.requireSha;
  } catch {
    return parseRequireShaFromToml(raw);
  }
}

/**
 * Reads `marketplace.require_sha` / `requireSha` across `GROK_MARKETPLACE_REQUIRE_SHA`, `GROK_CONFIG`,
 * and all user/managed/system TOML layers. Tighten-only and fail-closed on malformed layers.
 */
export async function readRequireShaFromConfig(
  agentHome: string,
  baseEnv: NodeJS.ProcessEnv,
  platform: NodeJS.Platform = process.platform,
  opts: { systemConfigDir?: string } = {},
): Promise<boolean> {
  const envVal = baseEnv.GROK_MARKETPLACE_REQUIRE_SHA?.trim().toLowerCase();
  if (envVal !== undefined && REQUIRE_SHA_TRUTHY.has(envVal)) return true;

  const grokConfig = baseEnv.GROK_CONFIG?.trim();
  if (grokConfig !== undefined && grokConfig !== '') {
    if (parseRequireShaFromOverlay(grokConfig)) return true;
  }

  const files: string[] = [
    join(agentHome, 'config.toml'),
    join(agentHome, 'requirements.toml'),
    join(agentHome, 'managed_config.toml'),
  ];
  const systemDir = opts.systemConfigDir ?? defaultSystemConfigDir(platform);
  if (systemDir !== undefined && systemDir !== '') {
    files.push(join(systemDir, 'requirements.toml'), join(systemDir, 'managed_config.toml'));
  }

  const seen = new Set<string>();
  for (const file of files) {
    if (seen.has(file)) continue;
    seen.add(file);
    const read = await readPolicyFileText(file);
    if (!read.present) continue;
    if (!read.ok) return true;
    if (parseRequireShaFromToml(read.text)) return true;
  }
  return false;
}

function extractPolicyMarketplaceEntry(raw: unknown, allowFileProtocol: boolean): string | null {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (trimmed === '') return null;
    const parsed = parseGitSourceInput(trimmed, { allowFileProtocol });
    return parsed.ok && parsed.value.ref === undefined && parsed.value.subdir === undefined ? parsed.value.url : null;
  }
  if (!isPlainObject(raw)) return null;
  const sourceKind =
    typeof raw.source === 'string'
      ? raw.source.trim().toLowerCase()
      : typeof raw.type === 'string'
        ? raw.type.trim().toLowerCase()
        : undefined;
  if (sourceKind === 'local' || sourceKind === 'directory' || sourceKind === 'file') {
    return null;
  }
  if (sourceKind === 'git' || sourceKind === 'url') {
    if (typeof raw.url !== 'string' || raw.url.trim() === '') return null;
    const parsed = parseGitSourceInput(raw.url.trim(), { allowFileProtocol });
    return parsed.ok && parsed.value.ref === undefined && parsed.value.subdir === undefined ? parsed.value.url : null;
  }
  if (sourceKind === 'github') {
    if (typeof raw.repo !== 'string' || raw.repo.trim() === '') return null;
    const parsed = parseGitSourceInput(raw.repo.trim());
    return parsed.ok &&
      parsed.value.origin === 'github' &&
      parsed.value.ref === undefined &&
      parsed.value.subdir === undefined
      ? parsed.value.url
      : null;
  }
  if (sourceKind === undefined) {
    if (typeof raw.url === 'string' && raw.url.trim() !== '') {
      const parsed = parseGitSourceInput(raw.url.trim(), { allowFileProtocol });
      return parsed.ok && parsed.value.ref === undefined && parsed.value.subdir === undefined ? parsed.value.url : null;
    }
    if (typeof raw.repo === 'string' && raw.repo.trim() !== '') {
      const parsed = parseGitSourceInput(raw.repo.trim());
      return parsed.ok &&
        parsed.value.origin === 'github' &&
        parsed.value.ref === undefined &&
        parsed.value.subdir === undefined
        ? parsed.value.url
        : null;
    }
  }
  return null;
}

type StrictMarketplacesLayerResult =
  | { kind: 'none' }
  | { kind: 'lockdown'; source: string }
  | { kind: 'allowlist'; entries: string[] };

function extractStrictMarketplacesLayer(
  data: Record<string, unknown>,
  sourceLabel: string,
  allowFileProtocol: boolean,
): StrictMarketplacesLayerResult {
  const hasSnake = Object.hasOwn(data, 'strict_known_marketplaces');
  const hasCamel = Object.hasOwn(data, 'strictKnownMarketplaces');
  if (!hasSnake && !hasCamel) return { kind: 'none' };

  if (hasSnake && hasCamel && !deepEqualPolicyValue(data.strict_known_marketplaces, data.strictKnownMarketplaces)) {
    return { kind: 'lockdown', source: sourceLabel };
  }

  const rawList = hasSnake ? data.strict_known_marketplaces : data.strictKnownMarketplaces;
  if (!Array.isArray(rawList) || rawList.length === 0) {
    return { kind: 'lockdown', source: sourceLabel };
  }

  const entries: string[] = [];
  for (const item of rawList) {
    const parsed = extractPolicyMarketplaceEntry(item, allowFileProtocol);
    if (parsed !== null) entries.push(parsed);
  }
  if (entries.length === 0) {
    return { kind: 'lockdown', source: sourceLabel };
  }
  return { kind: 'allowlist', entries };
}

/**
 * Evaluates all on-disk policy layers matching `mlx-agent`:
 * - Native TOML policy files (`<systemConfigDir>/requirements.toml`, `<agentHome>/requirements.toml`,
 *   `<agentHome>/managed_config.toml`, `<systemConfigDir>/managed_config.toml`)
 * - Claude advisory JSON (`managedSettingsPath` or platform default `managed-settings.json`)
 * - `require_sha` across env, `GROK_CONFIG`, `config.toml`, and every policy TOML layer.
 *
 * Fails closed on any present unreadable/malformed policy file, conflicting key spellings, or empty/local-only allowlist.
 */
export async function readLocalPolicyLayers(
  deps: Pick<
    MarketplaceDeps,
    'agentHome' | 'baseEnv' | 'platform' | 'systemConfigDir' | 'claudeManagedSettingsPath' | 'allowFileProtocol'
  >,
  opts: { managedSettingsPath?: string } = {},
): Promise<LocalPolicyLayersResult> {
  const allowFileProtocol = deps.allowFileProtocol === true;
  const systemDir = deps.systemConfigDir ?? defaultSystemConfigDir(deps.platform);

  let requireSha = await readRequireShaFromConfig(
    deps.agentHome,
    deps.baseEnv,
    deps.platform,
    systemDir === undefined ? {} : { systemConfigDir: systemDir },
  );

  const lockdownSources: string[] = [];
  const allowlistLayers: string[][] = [];

  const nativePolicyFiles: string[] = [];
  if (systemDir !== undefined && systemDir !== '') {
    nativePolicyFiles.push(join(systemDir, 'requirements.toml'));
  }
  nativePolicyFiles.push(join(deps.agentHome, 'requirements.toml'), join(deps.agentHome, 'managed_config.toml'));
  if (systemDir !== undefined && systemDir !== '') {
    nativePolicyFiles.push(join(systemDir, 'managed_config.toml'));
  }

  const seenNative = new Set<string>();
  for (const filePath of nativePolicyFiles) {
    if (seenNative.has(filePath)) continue;
    seenNative.add(filePath);
    const read = await readPolicyFileText(filePath);
    if (!read.present) continue;
    if (!read.ok) {
      lockdownSources.push(filePath);
      requireSha = true;
      continue;
    }
    const parsed = parseToml(read.text);
    if (!parsed.ok) {
      lockdownSources.push(filePath);
      requireSha = true;
      continue;
    }
    const shaCheck = extractRequireShaFromData(parsed.data);
    if (!shaCheck.ok) {
      lockdownSources.push(filePath);
      requireSha = true;
    } else if (shaCheck.requireSha) {
      requireSha = true;
    }
    const layer = extractStrictMarketplacesLayer(parsed.data, filePath, allowFileProtocol);
    if (layer.kind === 'lockdown') {
      lockdownSources.push(layer.source);
    } else if (layer.kind === 'allowlist') {
      allowlistLayers.push(layer.entries);
    }
  }

  const claudePath =
    opts.managedSettingsPath !== undefined && opts.managedSettingsPath.trim() !== ''
      ? opts.managedSettingsPath.trim()
      : deps.claudeManagedSettingsPath !== undefined
        ? deps.claudeManagedSettingsPath
        : defaultClaudeManagedSettingsPath(deps.platform);

  if (claudePath !== null && claudePath !== '') {
    const read = await readPolicyFileText(claudePath);
    if (read.present) {
      if (!read.ok) {
        lockdownSources.push(claudePath);
      } else {
        let parsedJson: unknown;
        try {
          parsedJson = JSON.parse(read.text);
        } catch {
          parsedJson = null;
        }
        if (!isPlainObject(parsedJson)) {
          lockdownSources.push(claudePath);
        } else {
          const layer = extractStrictMarketplacesLayer(parsedJson, claudePath, allowFileProtocol);
          if (layer.kind === 'lockdown') {
            lockdownSources.push(layer.source);
          } else if (layer.kind === 'allowlist') {
            allowlistLayers.push(layer.entries);
          }
        }
      }
    }
  }

  return {
    lockdownSources: [...new Set(lockdownSources)],
    allowlistLayers,
    requireSha,
  };
}

function extractAllowlistEntry(raw: unknown): string | null {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (trimmed === '') return null;
    // Allowlist entries in inspect output may be `owner/repo` or full git URLs.
    const parsed = parseGitSourceInput(trimmed);
    return parsed.ok ? parsed.value.url : trimmed;
  }
  if (!isPlainObject(raw)) return null;
  if (typeof raw.url === 'string' && raw.url.trim() !== '') return raw.url.trim();
  if (typeof raw.repo === 'string' && raw.repo.trim() !== '') {
    const parsed = parseGitSourceInput(raw.repo.trim());
    return parsed.ok ? parsed.value.url : null;
  }
  return null;
}

function extractLockdownSourceEntry(raw: unknown): string | null {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    return trimmed === '' ? null : trimmed;
  }
  if (!isPlainObject(raw)) return null;
  if (typeof raw.source !== 'string' || raw.source.trim() === '') return null;
  if (raw.advisory !== undefined && typeof raw.advisory !== 'boolean') return null;
  return raw.source.trim();
}

function extractManagedMarketplaces(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item === 'string') {
      const trimmed = item.trim();
      if (trimmed !== '') out.push(trimmed);
    } else if (isPlainObject(item)) {
      if (typeof item.name === 'string' && item.name.trim() !== '') {
        out.push(item.name.trim());
      } else if (typeof item.source === 'string' && item.source.trim() !== '') {
        out.push(item.source.trim());
      }
    }
  }
  return out;
}

function parseInspectSkills(raw: unknown): InspectSkill[] {
  if (!Array.isArray(raw)) return [];
  const out: InspectSkill[] = [];
  for (const item of raw) {
    if (!isPlainObject(item)) continue;
    if (typeof item.name !== 'string' || item.name.trim() === '') continue;
    const src = isPlainObject(item.source) ? item.source : null;
    const sourceType = src !== null && typeof src.type === 'string' ? src.type : 'user';
    const sourcePath = src !== null && typeof src.path === 'string' ? src.path : '';
    if (sourcePath === '') continue;
    const pluginName = src !== null && typeof src.plugin_name === 'string' ? src.plugin_name : undefined;
    const compatibilityStatus = typeof item.compatibilityStatus === 'string' ? item.compatibilityStatus : undefined;
    const disabled = item.disabled === true || compatibilityStatus === 'disabled';
    const shadowedBy =
      typeof item.shadowedBy === 'string'
        ? item.shadowedBy
        : typeof item.collidesWith === 'string'
          ? item.collidesWith
          : undefined;
    const invocableAs = typeof item.invocableAs === 'string' ? item.invocableAs : undefined;
    const vendor = typeof item.vendor === 'string' ? item.vendor : undefined;
    out.push({
      name: item.name,
      description: typeof item.description === 'string' ? item.description : '',
      sourceType,
      sourcePath,
      ...(pluginName === undefined ? {} : { pluginName }),
      userInvocable: item.userInvocable !== false,
      ...(vendor === undefined ? {} : { vendor }),
      ...(compatibilityStatus === undefined ? {} : { compatibilityStatus }),
      disabled,
      ...(shadowedBy === undefined ? {} : { shadowedBy }),
      ...(typeof item.collidesWith === 'string' ? { collidesWith: item.collidesWith } : {}),
      ...(invocableAs === undefined ? {} : { invocableAs }),
    });
  }
  return out;
}

/**
 * Runs `mlx-agent inspect --json` with `cwd` (empty `paths.workProcess` for user-only scope, or validated project dir).
 * Returns `null` when `mlx-agent` is unavailable or fails so callers can degrade gracefully.
 */
export async function runInspect(
  cwd: string,
  deps: MarketplaceDeps,
  signal?: AbortSignal,
): Promise<InspectReport | null> {
  const run = await runAgentCli(deps, ['inspect', '--json'], {
    cwd,
    ...(signal === undefined ? {} : { signal }),
    timeoutMs: INSPECT_TIMEOUT_MS,
    claudeCode: deps.claudeCode,
  });
  if (run === null || run.ended !== 'exit' || run.code !== 0) return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(run.stdout);
  } catch {
    return null;
  }
  if (!isPlainObject(parsed) || !isPlainObject(parsed.permissions)) return null;

  const perms = parsed.permissions;
  if (!Array.isArray(perms.marketplaceAllowlist) || !Array.isArray(perms.marketplaceLockdownSources)) {
    return null;
  }
  const marketplaceAllowlist: string[] = [];
  for (const entry of perms.marketplaceAllowlist) {
    const extracted = extractAllowlistEntry(entry);
    if (extracted === null) return null;
    marketplaceAllowlist.push(extracted);
  }
  const marketplaceLockdownSources: string[] = [];
  for (const entry of perms.marketplaceLockdownSources) {
    const extracted = extractLockdownSourceEntry(entry);
    if (extracted === null) return null;
    marketplaceLockdownSources.push(extracted);
  }
  const managedMarketplaces = extractManagedMarketplaces(perms.managedMarketplaces);
  const managedSettingsPath =
    typeof perms.managedSettingsPath === 'string' && perms.managedSettingsPath.trim() !== ''
      ? perms.managedSettingsPath.trim()
      : undefined;
  const requireShaFromConfig = await readRequireShaFromConfig(
    deps.agentHome,
    deps.baseEnv,
    deps.platform,
    deps.systemConfigDir === undefined ? {} : { systemConfigDir: deps.systemConfigDir },
  );
  const requireSha = requireShaFromConfig || perms.marketplaceRequireSha === true || perms.requireSha === true;

  return {
    projectTrusted: typeof parsed.projectTrusted === 'boolean' ? parsed.projectTrusted : null,
    skills: parseInspectSkills(parsed.skills),
    permissions: {
      marketplaceAllowlist,
      marketplaceLockdownSources,
      managedMarketplaces,
      ...(managedSettingsPath === undefined ? {} : { managedSettingsPath }),
    },
    requireSha,
  };
}

function normalizeAllowlistEntryForPolicy(entry: string): string {
  const trimmed = entry.trim();
  if (!trimmed.includes('://') && !trimmed.includes(':')) {
    const parsed = parseGitSourceInput(trimmed);
    if (parsed.ok) return normalizeGitUrlForPolicy(parsed.value.url);
  }
  return normalizeGitUrlForPolicy(trimmed);
}

/** Computes effective UI summary (`lockedDown`, `requireSha`, `allowlistCount`) across all policy layers. */
export function summarizeRemotePolicy(policy: RemotePolicy): SkillPolicyInfo {
  const allLayers: string[][] = [];
  if (policy.allowlistLayers !== undefined) {
    for (const layer of policy.allowlistLayers) {
      allLayers.push(layer);
    }
  }
  if (policy.allowlist.length > 0) {
    allLayers.push(policy.allowlist);
  }

  let effectiveAllowlist: Set<string> | null = null;
  for (const layer of allLayers) {
    const layerSet = new Set(layer.map((entry) => normalizeAllowlistEntryForPolicy(entry)));
    if (effectiveAllowlist === null) {
      effectiveAllowlist = layerSet;
    } else {
      const next = new Set<string>();
      for (const item of effectiveAllowlist) {
        if (layerSet.has(item)) next.add(item);
      }
      effectiveAllowlist = next;
    }
  }

  const disjointLockdown = effectiveAllowlist !== null && effectiveAllowlist.size === 0;
  return {
    lockedDown: policy.lockdownSources.length > 0 || disjointLockdown,
    requireSha: policy.requireSha,
    allowlistCount: effectiveAllowlist === null ? 0 : effectiveAllowlist.size,
  };
}

/**
 * Enforces marketplace lockdown, strictest-wins intersection across every allowlist layer
 * (scheme+host case-folded, stripping one trailing `.git`), and `require_sha` (full 40/64 hex commit SHA)
 * before any remote fetch.
 */
export function checkRemotePolicy(
  policy: RemotePolicy,
  gitUrl: string | null,
  ref: string | undefined,
  opts: { enforceRequireSha?: boolean } = {},
): void {
  if (policy.lockdownSources.length > 0) {
    throw new ApiError(
      'E_FORBIDDEN',
      'Remote skill installation is locked down by marketplace policy.',
      SKILL_REFUSAL_REASONS.policyBlocked,
    );
  }

  const layersToCheck: string[][] = [];
  if (policy.allowlistLayers !== undefined && policy.allowlistLayers.length > 0) {
    layersToCheck.push(...policy.allowlistLayers);
  }
  if (policy.allowlist.length > 0) {
    layersToCheck.push(policy.allowlist);
  }

  if (layersToCheck.length > 0) {
    if (gitUrl === null) {
      throw new ApiError(
        'E_FORBIDDEN',
        'This source is not permitted by your marketplace allowlist policy.',
        SKILL_REFUSAL_REASONS.policyBlocked,
      );
    }
    const target = normalizeGitUrlForPolicy(gitUrl);
    for (const layer of layersToCheck) {
      const allowedInLayer = layer.some((entry) => normalizeAllowlistEntryForPolicy(entry) === target);
      if (!allowedInLayer) {
        throw new ApiError(
          'E_FORBIDDEN',
          'This repository is not permitted by your marketplace allowlist policy.',
          SKILL_REFUSAL_REASONS.policyBlocked,
        );
      }
    }
  }

  if (opts.enforceRequireSha !== false && policy.requireSha) {
    if (ref === undefined || !isFullCommitSha(ref)) {
      throw new ApiError(
        'E_FORBIDDEN',
        'Marketplace policy requires a full commit SHA when installing from a remote repository.',
        SKILL_REFUSAL_REASONS.requireSha,
      );
    }
  }
}

async function readSafeJson(filePath: string): Promise<unknown> {
  const st = await lstatOrNull(filePath);
  if (st === null || st.isSymbolicLink() || !st.isFile() || st.size > MAX_FILE_BYTES * 8) return null;
  try {
    return JSON.parse(await readFile(filePath, 'utf8'));
  } catch {
    return null;
  }
}

/** Reads `[remote "origin"] url = ...` from `.git/config` without running git (never follows symlinks). */
export async function readGitOriginUrl(repoDir: string): Promise<string | null> {
  const repoSt = await lstatOrNull(repoDir);
  if (repoSt === null || repoSt.isSymbolicLink() || !repoSt.isDirectory()) return null;
  const gitSt = await lstatOrNull(join(repoDir, '.git'));
  if (gitSt === null || gitSt.isSymbolicLink() || !gitSt.isDirectory()) return null;
  const configPath = join(repoDir, '.git', 'config');
  const st = await lstatOrNull(configPath);
  if (st === null || st.isSymbolicLink() || !st.isFile() || st.size > MAX_FILE_BYTES) return null;
  let text: string;
  try {
    text = await readFile(configPath, 'utf8');
  } catch {
    return null;
  }
  let inOrigin = false;
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim();
    if (line === '' || line.startsWith('#') || line.startsWith(';')) continue;
    if (line.startsWith('[')) {
      inOrigin = line.toLowerCase() === '[remote "origin"]';
      continue;
    }
    if (!inOrigin) continue;
    const eq = line.indexOf('=');
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim().toLowerCase();
    if (key === 'url') {
      const value = line.slice(eq + 1).trim();
      return value === '' ? null : value;
    }
  }
  return null;
}

/** Reads the HEAD commit SHA of a local git checkout without spawning git. */
export async function readGitHeadSha(repoDir: string): Promise<string | null> {
  const gitDir = join(repoDir, '.git');
  const headPath = join(gitDir, 'HEAD');
  const headSt = await lstatOrNull(headPath);
  if (headSt === null || headSt.isSymbolicLink() || !headSt.isFile() || headSt.size > 4096) return null;
  let headText: string;
  try {
    headText = (await readFile(headPath, 'utf8')).trim();
  } catch {
    return null;
  }
  if (isFullCommitSha(headText)) return headText.toLowerCase();
  if (!headText.startsWith('ref:')) return null;
  const refName = headText.slice(4).trim();
  const safeRef = normalizeRelSubdir(refName);
  if (safeRef === null) return null;

  // Try loose ref `.git/<refName>`
  const loosePath = join(gitDir, ...safeRef.split('/'));
  const looseSt = await lstatOrNull(loosePath);
  if (looseSt !== null && !looseSt.isSymbolicLink() && looseSt.isFile() && looseSt.size <= 4096) {
    try {
      const sha = (await readFile(loosePath, 'utf8')).trim();
      if (isFullCommitSha(sha)) return sha.toLowerCase();
    } catch {
      // Fall through to packed-refs
    }
  }

  // Fallback to `.git/packed-refs`
  const packedPath = join(gitDir, 'packed-refs');
  const packedSt = await lstatOrNull(packedPath);
  if (packedSt === null || packedSt.isSymbolicLink() || !packedSt.isFile() || packedSt.size > MAX_FILE_BYTES * 8) {
    return null;
  }
  try {
    const packed = await readFile(packedPath, 'utf8');
    for (const rawLine of packed.split('\n')) {
      const line = rawLine.trim();
      if (line === '' || line.startsWith('#') || line.startsWith('^')) continue;
      const space = line.indexOf(' ');
      if (space === -1) continue;
      const sha = line.slice(0, space).trim();
      const target = line.slice(space + 1).trim();
      if (target === safeRef && isFullCommitSha(sha)) return sha.toLowerCase();
    }
  } catch {
    return null;
  }
  return null;
}

interface PluginIndexEntry {
  sha?: string;
  skillCount?: number;
  hasHooks?: boolean;
  hasMcp?: boolean;
}

async function readPluginIndex(dirPath: string): Promise<Map<string, PluginIndexEntry>> {
  const out = new Map<string, PluginIndexEntry>();
  const candidates = [
    join(dirPath, '.grok-plugin', 'plugin-index.json'),
    join(dirPath, '.claude-plugin', 'plugin-index.json'),
    join(dirPath, 'plugin-index.json'),
  ];
  for (const path of candidates) {
    const raw = await readSafeJson(path);
    if (!isPlainObject(raw) || !isPlainObject(raw.plugins)) continue;
    for (const [name, entry] of Object.entries(raw.plugins)) {
      if (!isPlainObject(entry)) continue;
      const components = isPlainObject(entry.components) ? entry.components : null;
      const skills = components !== null && Array.isArray(components.skills) ? components.skills.length : undefined;
      const hooks = components !== null && Array.isArray(components.hooks) ? components.hooks.length > 0 : undefined;
      const mcps =
        components !== null &&
        (Array.isArray(components.mcpServers)
          ? components.mcpServers.length > 0
          : Array.isArray(components.mcp_servers)
            ? components.mcp_servers.length > 0
            : undefined);
      const sha = typeof entry.sha === 'string' && isFullCommitSha(entry.sha) ? entry.sha.toLowerCase() : undefined;
      out.set(name, {
        ...(sha === undefined ? {} : { sha }),
        ...(skills === undefined ? {} : { skillCount: skills }),
        ...(hooks === undefined ? {} : { hasHooks: hooks }),
        ...(mcps === undefined ? {} : { hasMcp: mcps }),
      });
    }
    break;
  }
  return out;
}

export interface ParsedMarketplaceCatalog {
  manifestName?: string;
  description?: string;
  dirPath: string;
  originUrl?: string;
  headSha?: string;
  syncedAt?: number;
  entries: MarketplaceCatalogEntry[];
}

function extractValidatedSourceRef(
  rawSource: Record<string, unknown>,
  fallbackRef?: string,
): { ok: true; ref?: string } | { ok: false } {
  let refVal: string | undefined;
  if (rawSource.ref !== undefined && rawSource.ref !== null) {
    if (typeof rawSource.ref !== 'string') return { ok: false };
    const trimmed = rawSource.ref.trim();
    if (trimmed !== '') {
      if (!isValidGitRef(trimmed)) return { ok: false };
      refVal = trimmed;
    }
  }
  let branchVal: string | undefined;
  if (rawSource.branch !== undefined && rawSource.branch !== null) {
    if (typeof rawSource.branch !== 'string') return { ok: false };
    const trimmed = rawSource.branch.trim();
    if (trimmed !== '') {
      if (!isValidGitRef(trimmed)) return { ok: false };
      branchVal = trimmed;
    }
  }
  const chosen = refVal ?? branchVal ?? fallbackRef;
  if (chosen !== undefined && !isValidGitRef(chosen)) return { ok: false };
  return chosen === undefined ? { ok: true } : { ok: true, ref: chosen };
}

function parsePluginSource(
  rawSource: unknown,
  rawSkills: unknown,
): {
  sourceKind: 'local' | 'external-git' | 'unsupported';
  sourceUrl?: string;
  sourceRef?: string;
  sourceSha?: string;
  sourceSubdir?: string;
  explicitSkillDirs?: string[];
} {
  let explicitSkillDirs: string[] | undefined;
  if (Array.isArray(rawSkills)) {
    const dirs: string[] = [];
    for (const item of rawSkills) {
      if (typeof item !== 'string') continue;
      const norm = normalizeRelSubdir(item);
      if (norm !== null) dirs.push(norm);
    }
    if (dirs.length > 0) explicitSkillDirs = dirs;
  }

  if (typeof rawSource === 'string') {
    const norm = normalizeRelSubdir(rawSource, { allowDot: true });
    if (norm === null) return { sourceKind: 'unsupported' };
    return {
      sourceKind: 'local',
      sourceSubdir: norm,
      ...(explicitSkillDirs === undefined ? {} : { explicitSkillDirs }),
    };
  }

  if (!isPlainObject(rawSource)) return { sourceKind: 'unsupported' };

  const kind =
    typeof rawSource.source === 'string'
      ? rawSource.source.toLowerCase()
      : typeof rawSource.type === 'string'
        ? rawSource.type.toLowerCase()
        : '';

  if (kind === 'local') {
    if (typeof rawSource.path !== 'string') return { sourceKind: 'unsupported' };
    const norm = normalizeRelSubdir(rawSource.path, { allowDot: true });
    if (norm === null) return { sourceKind: 'unsupported' };
    return {
      sourceKind: 'local',
      sourceSubdir: norm,
      ...(explicitSkillDirs === undefined ? {} : { explicitSkillDirs }),
    };
  }

  if (kind === 'url' || kind === 'git' || kind === 'git-subdir') {
    if (typeof rawSource.url !== 'string' || rawSource.url.trim() === '') return { sourceKind: 'unsupported' };
    const validatedRef = extractValidatedSourceRef(rawSource);
    if (!validatedRef.ok) return { sourceKind: 'unsupported' };
    const sourceRef = validatedRef.ref;
    const sourceSha =
      typeof rawSource.sha === 'string' && isFullCommitSha(rawSource.sha.trim())
        ? rawSource.sha.trim().toLowerCase()
        : undefined;
    let sourceSubdir: string | undefined;
    if (typeof rawSource.path === 'string' && rawSource.path.trim() !== '') {
      const norm = normalizeRelSubdir(rawSource.path.trim(), { allowDot: true });
      if (norm === null) return { sourceKind: 'unsupported' };
      if (norm !== '') sourceSubdir = norm;
    }
    return {
      sourceKind: 'external-git',
      sourceUrl: rawSource.url.trim(),
      ...(sourceRef === undefined ? {} : { sourceRef }),
      ...(sourceSha === undefined ? {} : { sourceSha }),
      ...(sourceSubdir === undefined ? {} : { sourceSubdir }),
      ...(explicitSkillDirs === undefined ? {} : { explicitSkillDirs }),
    };
  }

  if (kind === 'github' && typeof rawSource.repo === 'string') {
    const parsed = parseGitSourceInput(rawSource.repo.trim());
    if (!parsed.ok) return { sourceKind: 'unsupported' };
    const validatedRef = extractValidatedSourceRef(rawSource, parsed.value.ref);
    if (!validatedRef.ok) return { sourceKind: 'unsupported' };
    const sourceRef = validatedRef.ref;
    const sourceSha =
      typeof rawSource.sha === 'string' && isFullCommitSha(rawSource.sha.trim())
        ? rawSource.sha.trim().toLowerCase()
        : undefined;
    let sourceSubdir = parsed.value.subdir;
    if (typeof rawSource.path === 'string' && rawSource.path.trim() !== '') {
      const norm = normalizeRelSubdir(rawSource.path.trim(), { allowDot: true });
      if (norm === null) return { sourceKind: 'unsupported' };
      if (norm !== '') sourceSubdir = norm;
    }
    return {
      sourceKind: 'external-git',
      sourceUrl: parsed.value.url,
      ...(sourceRef === undefined ? {} : { sourceRef }),
      ...(sourceSha === undefined ? {} : { sourceSha }),
      ...(sourceSubdir === undefined ? {} : { sourceSubdir }),
      ...(explicitSkillDirs === undefined ? {} : { explicitSkillDirs }),
    };
  }

  // `command` and any unknown source type are refused / never executed.
  return { sourceKind: 'unsupported' };
}

/**
 * Parses `.grok-plugin/marketplace.json` or `.claude-plugin/marketplace.json` (plus optional `plugin-index.json`)
 * inside `dirPath`. Handles local plugin folders, Anthropic `"source": "./" + skills: [...]`, and external git URLs.
 */
export async function parseMarketplaceDir(
  marketplaceName: string,
  dirPath: string,
): Promise<ParsedMarketplaceCatalog | null> {
  const dirSt = await lstatOrNull(dirPath);
  if (dirSt === null || !dirSt.isDirectory()) return null;

  const manifestPaths = [
    join(dirPath, '.grok-plugin', 'marketplace.json'),
    join(dirPath, '.claude-plugin', 'marketplace.json'),
  ];
  let manifest: Record<string, unknown> | null = null;
  for (const path of manifestPaths) {
    const raw = await readSafeJson(path);
    if (isPlainObject(raw) && Array.isArray(raw.plugins)) {
      manifest = raw;
      break;
    }
  }
  if (manifest === null) return null;

  const indexMap = await readPluginIndex(dirPath);
  const originUrl = await readGitOriginUrl(dirPath);
  const headSha = await readGitHeadSha(dirPath);
  const syncedAt = await stat(dirPath)
    .then((s) => Math.round(s.mtimeMs))
    .catch(() => undefined);

  const meta = isPlainObject(manifest.metadata) ? manifest.metadata : null;
  const manifestName =
    typeof manifest.name === 'string' && manifest.name.trim() !== '' ? manifest.name.trim() : undefined;
  const description =
    typeof manifest.description === 'string' && manifest.description.trim() !== ''
      ? manifest.description.trim()
      : meta !== null && typeof meta.description === 'string' && meta.description.trim() !== ''
        ? meta.description.trim()
        : undefined;

  const entries: MarketplaceCatalogEntry[] = [];
  for (const rawPlugin of manifest.plugins as unknown[]) {
    if (!isPlainObject(rawPlugin)) continue;
    const name = typeof rawPlugin.name === 'string' ? rawPlugin.name.trim() : '';
    if (name === '') continue;

    const pluginDesc = typeof rawPlugin.description === 'string' ? rawPlugin.description.trim() : '';
    const version =
      typeof rawPlugin.version === 'string' && rawPlugin.version.trim() !== '' ? rawPlugin.version.trim() : undefined;
    const category =
      typeof rawPlugin.category === 'string' && rawPlugin.category.trim() !== ''
        ? rawPlugin.category.trim()
        : undefined;
    const tags = Array.isArray(rawPlugin.tags)
      ? (rawPlugin.tags.filter((t): t is string => typeof t === 'string' && t.trim() !== '') as string[])
      : undefined;

    const parsedSource = parsePluginSource(rawPlugin.source, rawPlugin.skills);
    const idxEntry = indexMap.get(name);
    const sourceSha = parsedSource.sourceSha ?? idxEntry?.sha;

    let skillCount: number | null = idxEntry?.skillCount ?? null;
    let hasHooks = idxEntry?.hasHooks ?? false;
    let hasMcp = idxEntry?.hasMcp ?? false;
    let noSkillsKnown = false;

    if (parsedSource.sourceKind === 'local') {
      try {
        const pluginDir = await resolveSafeChildDir(dirPath, parsedSource.sourceSubdir ?? '');
        if (pluginDir !== null) {
          const discovered = await discoverSkillsInDir(pluginDir, {
            ...(parsedSource.explicitSkillDirs === undefined
              ? {}
              : { explicitSkillDirs: parsedSource.explicitSkillDirs }),
            fallbackName: name,
          });
          const skipped = await detectHooksOrMcp(pluginDir);
          skillCount = discovered.length;
          noSkillsKnown = skillCount === 0;
          hasHooks = hasHooks || skipped.some((s) => s.toLowerCase().includes('hook'));
          hasMcp = hasMcp || skipped.some((s) => s.toLowerCase().includes('mcp'));
        } else {
          skillCount = 0;
          noSkillsKnown = true;
        }
      } catch {
        // Leave skillCount null if disk probe hits an error so plan() reports the real refusal.
      }
    } else if (parsedSource.sourceKind === 'unsupported') {
      skillCount = 0;
      noSkillsKnown = true;
    }

    entries.push({
      marketplace: marketplaceName,
      name,
      description: pluginDesc,
      ...(version === undefined ? {} : { version }),
      ...(category === undefined ? {} : { category }),
      ...(tags === undefined || tags.length === 0 ? {} : { tags }),
      sourceKind: parsedSource.sourceKind,
      ...(parsedSource.sourceUrl === undefined ? {} : { sourceUrl: parsedSource.sourceUrl }),
      ...(parsedSource.sourceRef === undefined ? {} : { sourceRef: parsedSource.sourceRef }),
      ...(sourceSha === undefined ? {} : { sourceSha }),
      ...(parsedSource.sourceSubdir === undefined ? {} : { sourceSubdir: parsedSource.sourceSubdir }),
      ...(parsedSource.explicitSkillDirs === undefined ? {} : { explicitSkillDirs: parsedSource.explicitSkillDirs }),
      skillCount,
      hasHooks,
      hasMcp,
      noSkillsKnown,
    });
  }

  return {
    ...(manifestName === undefined ? {} : { manifestName }),
    ...(description === undefined ? {} : { description }),
    dirPath,
    ...(originUrl === null ? {} : { originUrl }),
    ...(headSha === null ? {} : { headSha }),
    ...(syncedAt === undefined ? {} : { syncedAt }),
    entries,
  };
}

async function scanMarketplaceCacheRoot(rootDir: string): Promise<ParsedMarketplaceCatalog[]> {
  const rootSt = await lstatOrNull(rootDir);
  if (rootSt === null || !rootSt.isDirectory()) return [];
  let names: string[];
  try {
    names = (await readdir(rootDir)).sort();
  } catch {
    return [];
  }
  const out: ParsedMarketplaceCatalog[] = [];
  for (const name of names) {
    if (name.startsWith('.') || name.endsWith('.lock')) continue;
    const candidate = join(rootDir, name);
    const st = await lstatOrNull(candidate);
    if (st === null || st.isSymbolicLink() || !st.isDirectory()) continue;
    const parsed = await parseMarketplaceDir(name, candidate);
    if (parsed !== null) out.push(parsed);
  }
  return out;
}

interface RawCliMarketplace {
  name: string;
  kind: 'git' | 'local';
  url?: string;
  branch?: string | null;
  path?: string;
}

function parseCliMarketplaceList(stdout: string): RawCliMarketplace[] {
  let raw: unknown;
  try {
    raw = JSON.parse(stdout);
  } catch {
    return [];
  }
  if (!Array.isArray(raw)) return [];
  const out: RawCliMarketplace[] = [];
  for (const item of raw) {
    if (!isPlainObject(item) || typeof item.name !== 'string' || item.name.trim() === '') continue;
    const src = isPlainObject(item.source) ? item.source : {};
    if (item.kind === 'local' || typeof src.path === 'string') {
      out.push({
        name: item.name.trim(),
        kind: 'local',
        ...(typeof src.path === 'string' ? { path: src.path } : {}),
      });
    } else {
      const branch =
        src.branch === null
          ? null
          : typeof src.branch === 'string' && src.branch.trim() !== '' && isValidGitRef(src.branch.trim())
            ? src.branch.trim()
            : undefined;
      out.push({
        name: item.name.trim(),
        kind: 'git',
        ...(typeof src.url === 'string' ? { url: src.url } : {}),
        ...(branch === undefined ? {} : { branch }),
      });
    }
  }
  return out;
}

interface CliAvailablePlugin {
  status: string;
  name: string;
  version?: string;
  description: string;
  marketplace: string;
  skillCount: number;
  hasHooks: boolean;
  hasMcp: boolean;
}

interface CliPluginListResult {
  ok: boolean;
  available: CliAvailablePlugin[];
  installedByMarketplace: Map<string, number>;
}

function parseCliPluginList(stdout: string): CliPluginListResult {
  const available: CliAvailablePlugin[] = [];
  const installedByMarketplace = new Map<string, number>();
  let raw: unknown;
  try {
    raw = JSON.parse(stdout);
  } catch {
    return { ok: false, available, installedByMarketplace };
  }
  if (!Array.isArray(raw)) return { ok: false, available, installedByMarketplace };
  for (const item of raw) {
    if (!isPlainObject(item)) {
      return { ok: false, available: [], installedByMarketplace: new Map() };
    }
    const status = typeof item.status === 'string' ? item.status : '';
    const marketplace = typeof item.marketplace === 'string' ? item.marketplace.trim() : '';
    const name = typeof item.name === 'string' ? item.name.trim() : '';
    if (marketplace === '' || name === '') continue;
    if (status !== 'available') {
      installedByMarketplace.set(marketplace, (installedByMarketplace.get(marketplace) ?? 0) + 1);
      continue;
    }
    available.push({
      status,
      name,
      ...(typeof item.version === 'string' && item.version.trim() !== '' ? { version: item.version.trim() } : {}),
      description: typeof item.description === 'string' ? item.description : '',
      marketplace,
      skillCount: typeof item.skill_count === 'number' ? item.skill_count : 0,
      hasHooks: item.has_hooks === true,
      hasMcp: item.has_mcp === true,
    });
  }
  return { ok: true, available, installedByMarketplace };
}

async function listCliPlugins(deps: MarketplaceDeps, signal?: AbortSignal): Promise<CliPluginListResult> {
  const availRun = await runAgentCli(deps, ['plugin', 'list', '--json', '--available'], {
    ...(signal === undefined ? {} : { signal }),
    timeoutMs: MARKETPLACE_LIST_TIMEOUT_MS,
    claudeCode: deps.claudeCode,
  });
  if (availRun === null || availRun.ended !== 'exit' || availRun.code !== 0) {
    return { ok: false, available: [], installedByMarketplace: new Map() };
  }
  return parseCliPluginList(availRun.stdout);
}

export interface ResolvedMarketplacePlugin {
  sourceInfo: MarketplaceSourceInfo;
  entry: MarketplaceCatalogEntry;
  cacheDir?: string;
  cacheHeadSha?: string;
}

interface LoadedMarketplaces {
  response: MarketplacesResponse;
  catalogBySource: Map<string, ParsedMarketplaceCatalog>;
}

async function loadMarketplacesInternal(deps: MarketplaceDeps, signal?: AbortSignal): Promise<LoadedMarketplaces> {
  const listRun = await runAgentCli(deps, ['plugin', 'marketplace', 'list', '--json'], {
    ...(signal === undefined ? {} : { signal }),
    timeoutMs: MARKETPLACE_LIST_TIMEOUT_MS,
    claudeCode: deps.claudeCode,
  });
  if (listRun === null) {
    return {
      response: { agentAvailable: false, sources: [], entries: [] },
      catalogBySource: new Map(),
    };
  }
  if (listRun.ended === 'aborted') {
    throw new ApiError('E_BAD_REQUEST', 'Marketplace listing was cancelled.', SKILL_REFUSAL_REASONS.aborted);
  }
  const cliSources = listRun.ended === 'exit' && listRun.code === 0 ? parseCliMarketplaceList(listRun.stdout) : [];

  const cliPlugins = await listCliPlugins(deps, signal);

  // Scan on-disk marketplace caches (agentHome first, then Claude fallback when Claude Code compat is on).
  // Only retain checkouts with a verified `originUrl`, deduplicated strictly by normalized `originUrl`.
  const cachedCatalogs: ParsedMarketplaceCatalog[] = [];
  const seenOriginUrls = new Set<string>();
  const addCachedCatalog = (cat: ParsedMarketplaceCatalog): void => {
    if (cat.originUrl === undefined) return;
    const normUrl = normalizeGitUrlForPolicy(cat.originUrl);
    if (seenOriginUrls.has(normUrl)) return;
    seenOriginUrls.add(normUrl);
    cachedCatalogs.push(cat);
  };
  for (const cat of await scanMarketplaceCacheRoot(join(deps.agentHome, 'marketplace-cache'))) {
    addCachedCatalog(cat);
  }
  if (deps.claudeCode) {
    for (const cat of await scanMarketplaceCacheRoot(join(deps.homeDir, '.claude', 'plugins', 'marketplaces'))) {
      addCachedCatalog(cat);
    }
  }

  const sources: MarketplaceSourceInfo[] = [];
  const allEntries: MarketplaceCatalogEntry[] = [];
  const catalogBySource = new Map<string, ParsedMarketplaceCatalog>();

  for (const src of cliSources) {
    let catalog: ParsedMarketplaceCatalog | null = null;
    if (src.kind === 'local' && src.path !== undefined) {
      catalog = await parseMarketplaceDir(src.name, src.path);
    } else if (src.kind === 'git' && src.url !== undefined) {
      const wantedUrl = normalizeGitUrlForPolicy(src.url);
      catalog =
        cachedCatalogs.find((c) => c.originUrl !== undefined && normalizeGitUrlForPolicy(c.originUrl) === wantedUrl) ??
        null;
    }

    const entryMap = new Map<string, MarketplaceCatalogEntry>();
    if (catalog !== null) {
      catalogBySource.set(src.name, catalog);
      for (const entry of catalog.entries) {
        if (src.kind === 'local' && entry.sourceKind === 'local' && entry.sourceSha !== undefined) {
          const { sourceSha: _ignored, ...rest } = entry;
          entryMap.set(entry.name, { ...rest, marketplace: src.name });
        } else {
          entryMap.set(entry.name, { ...entry, marketplace: src.name });
        }
      }
    }

    // Merge CLI `--available` entries (fills in anything not in cache, and enriches hooks/MCP hints).
    for (const cliEntry of cliPlugins.available) {
      if (cliEntry.marketplace !== src.name) continue;
      const existing = entryMap.get(cliEntry.name);
      if (existing !== undefined) {
        existing.hasHooks = existing.hasHooks || cliEntry.hasHooks;
        existing.hasMcp = existing.hasMcp || cliEntry.hasMcp;
        if (existing.description === '' && cliEntry.description !== '') {
          existing.description = cliEntry.description;
        }
        if (existing.version === undefined && cliEntry.version !== undefined) {
          existing.version = cliEntry.version;
        }
        continue;
      }
      entryMap.set(cliEntry.name, {
        marketplace: src.name,
        name: cliEntry.name,
        description: cliEntry.description,
        ...(cliEntry.version === undefined ? {} : { version: cliEntry.version }),
        sourceKind: 'external-git',
        skillCount: cliEntry.skillCount > 0 ? cliEntry.skillCount : null,
        hasHooks: cliEntry.hasHooks,
        hasMcp: cliEntry.hasMcp,
        noSkillsKnown: false,
      });
    }

    const sourceEntries = [...entryMap.values()].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    allEntries.push(...sourceEntries);

    sources.push({
      name: src.name,
      kind: src.kind,
      ...(src.url === undefined ? {} : { url: src.url }),
      ...(src.branch === undefined ? {} : { branch: src.branch }),
      ...(src.path === undefined ? {} : { path: src.path }),
      ...(catalog?.description === undefined ? {} : { description: catalog.description }),
      ...(catalog?.syncedAt === undefined ? {} : { syncedAt: catalog.syncedAt }),
      entryCount: sourceEntries.length,
      installedPluginCount: cliPlugins.ok ? (cliPlugins.installedByMarketplace.get(src.name) ?? 0) : null,
    });
  }

  return {
    response: { agentAvailable: true, sources, entries: allEntries },
    catalogBySource,
  };
}

export async function listMarketplaces(deps: MarketplaceDeps, signal?: AbortSignal): Promise<MarketplacesResponse> {
  const loaded = await loadMarketplacesInternal(deps, signal);
  return loaded.response;
}

export async function resolveMarketplacePlugin(
  marketplaceName: string,
  pluginName: string,
  deps: MarketplaceDeps,
  signal?: AbortSignal,
): Promise<ResolvedMarketplacePlugin | null> {
  const loaded = await loadMarketplacesInternal(deps, signal);
  const sourceInfo = loaded.response.sources.find((s) => s.name === marketplaceName);
  const entry = loaded.response.entries.find((e) => e.marketplace === marketplaceName && e.name === pluginName);
  if (sourceInfo === undefined || entry === undefined) return null;
  const catalog = loaded.catalogBySource.get(marketplaceName);
  return {
    sourceInfo,
    entry,
    ...(catalog?.dirPath === undefined ? {} : { cacheDir: catalog.dirPath }),
    ...(catalog?.headSha === undefined ? {} : { cacheHeadSha: catalog.headSha }),
  };
}

function validateMarketplaceArg(raw: string, label: string): string {
  const trimmed = raw.trim();
  if (trimmed === '' || trimmed.length > 2048 || hasControlOrNull(trimmed) || trimmed.startsWith('-')) {
    throw new ApiError('E_BAD_REQUEST', `Invalid ${label}.`, SKILL_REFUSAL_REASONS.invalidSource);
  }
  return trimmed;
}

function mapMarketplaceCliError(run: GitRun, fallbackMessage: string): never {
  if (run.ended === 'aborted') {
    throw new ApiError('E_BAD_REQUEST', 'Marketplace operation was cancelled.', SKILL_REFUSAL_REASONS.aborted);
  }
  if (run.ended === 'timeout') {
    throw new ApiError('E_TIMEOUT', 'Marketplace operation timed out.', SKILL_REFUSAL_REASONS.fetchFailed);
  }
  const lower = `${run.stderr}\n${run.stdout}`.toLowerCase();
  if (lower.includes('allowlist') || lower.includes('locked down') || lower.includes('policy')) {
    throw new ApiError('E_FORBIDDEN', 'This marketplace is blocked by policy.', SKILL_REFUSAL_REASONS.policyBlocked);
  }
  if (lower.includes('already exists') || lower.includes('already configured') || lower.includes('already added')) {
    throw ApiError.conflict('This marketplace source is already configured.', SKILL_REFUSAL_REASONS.conflict);
  }
  if (lower.includes('not found')) {
    throw new ApiError('E_NOT_FOUND', 'Marketplace source was not found.', SKILL_REFUSAL_REASONS.sourceMissing);
  }
  throw new ApiError('E_BAD_REQUEST', fallbackMessage, SKILL_REFUSAL_REASONS.fetchFailed);
}

/** Delegates `mlx-agent plugin marketplace add -- <source>` (never edits `config.toml` directly). */
export async function addMarketplace(source: string, deps: MarketplaceDeps, signal?: AbortSignal): Promise<void> {
  const cleaned = validateMarketplaceArg(source, 'marketplace source');
  if (cleaned.includes(' ') || cleaned.includes('\t')) {
    // Local paths may contain spaces, but remote URLs/shorthands cannot.
    const looksLikePath = cleaned.startsWith('/') || cleaned.startsWith('./') || cleaned.startsWith('../');
    if (!looksLikePath) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Marketplace source URL cannot contain spaces.',
        SKILL_REFUSAL_REASONS.invalidSource,
      );
    }
  }
  const run = await runAgentCli(deps, ['plugin', 'marketplace', 'add', '--', cleaned], {
    ...(signal === undefined ? {} : { signal }),
    timeoutMs: MARKETPLACE_MUTATE_TIMEOUT_MS,
    claudeCode: deps.claudeCode,
  });
  if (run === null) {
    throw new ApiError(
      'E_UNAVAILABLE',
      'MLX Agent is not installed or unavailable.',
      SKILL_REFUSAL_REASONS.agentUnavailable,
    );
  }
  if (run.ended !== 'exit' || run.code !== 0) {
    mapMarketplaceCliError(run, 'Could not add marketplace source. Check the URL or folder path and try again.');
  }
}

/** Delegates `mlx-agent plugin marketplace update [-- <name>]`. */
export async function refreshMarketplace(
  name: string | undefined,
  deps: MarketplaceDeps,
  signal?: AbortSignal,
): Promise<void> {
  const args = ['plugin', 'marketplace', 'update'];
  if (name !== undefined) {
    args.push('--', validateMarketplaceArg(name, 'marketplace name'));
  }
  const run = await runAgentCli(deps, args, {
    ...(signal === undefined ? {} : { signal }),
    timeoutMs: MARKETPLACE_MUTATE_TIMEOUT_MS,
    claudeCode: deps.claudeCode,
  });
  if (run === null) {
    throw new ApiError(
      'E_UNAVAILABLE',
      'MLX Agent is not installed or unavailable.',
      SKILL_REFUSAL_REASONS.agentUnavailable,
    );
  }
  if (run.ended !== 'exit' || run.code !== 0) {
    mapMarketplaceCliError(run, 'Could not refresh marketplace source.');
  }
}

/** Delegates `mlx-agent plugin marketplace remove -- <name>`. */
export async function removeMarketplace(name: string, deps: MarketplaceDeps, signal?: AbortSignal): Promise<void> {
  const cleaned = validateMarketplaceArg(name, 'marketplace name');
  const run = await runAgentCli(deps, ['plugin', 'marketplace', 'remove', '--', cleaned], {
    ...(signal === undefined ? {} : { signal }),
    timeoutMs: MARKETPLACE_MUTATE_TIMEOUT_MS,
    claudeCode: deps.claudeCode,
  });
  if (run === null) {
    throw new ApiError(
      'E_UNAVAILABLE',
      'MLX Agent is not installed or unavailable.',
      SKILL_REFUSAL_REASONS.agentUnavailable,
    );
  }
  if (run.ended !== 'exit' || run.code !== 0) {
    mapMarketplaceCliError(run, 'Could not remove marketplace source.');
  }
}
