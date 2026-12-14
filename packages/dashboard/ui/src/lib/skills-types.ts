/** Wire shapes of user & project skills and plugin marketplaces: the SPA's copy of `src/chat/user-skills/types.ts`. */

export type SkillScope = 'user' | 'project';

export type SkillOrigin =
  | 'github'
  | 'git'
  | 'marketplace'
  | 'local'
  | 'manual'
  | 'agents'
  | 'claude'
  | 'cursor'
  | 'bundled';

export const SKILL_REFUSAL_REASONS = {
  noSkillsFound: 'no-skills-found',
  invalidSource: 'invalid-source',
  gitUnavailable: 'git-unavailable',
  fetchFailed: 'fetch-failed',
  policyBlocked: 'policy-blocked',
  requireSha: 'require-sha',
  planExpired: 'plan-expired',
  conflict: 'conflict',
  localEdits: 'local-edits',
  symlinkBlocked: 'symlink-blocked',
  tooLarge: 'too-large',
  invalidSkill: 'invalid-skill',
  notManaged: 'not-managed',
  sourceMissing: 'source-missing',
  agentUnavailable: 'agent-unavailable',
  aborted: 'aborted',
  cwdInvalid: 'cwd-invalid',
} as const;

export type SkillRefusalReason = (typeof SKILL_REFUSAL_REASONS)[keyof typeof SKILL_REFUSAL_REASONS];

export type SkillProvenanceSource =
  | {
      kind: 'git';
      raw: string;
      url: string;
      ref?: string;
      subdir?: string;
      sha: string;
    }
  | {
      kind: 'marketplace';
      marketplace: string;
      plugin: string;
      sourceKind?: 'local' | 'external-git';
      marketplaceUrl?: string;
      marketplacePath?: string;
      sourceUrl?: string;
      subdir?: string;
      sha?: string;
    }
  | {
      kind: 'local';
      path: string;
    };

export interface SkillProvenance {
  scope: SkillScope;
  targetRoot: string;
  name: string;
  source: SkillProvenanceSource;
  installedAt: number;
  updatedAt: number;
  /** Relative POSIX path (e.g. `SKILL.md`, `scripts/run.sh`) → SHA-256 hex digest. */
  files: Record<string, string>;
  /** Hooks or MCP descriptors present in the upstream source that Portato intentionally skipped. */
  skippedHooksOrMcp?: string[];
}

export interface SkillFileInfo {
  path: string;
  bytes: number;
  isScript: boolean;
  executable?: boolean;
}

export type SkillWarning =
  | { kind: 'skipped-hooks-or-mcp'; skipped: string[] }
  | { kind: 'skipped-reserved-skills'; skipped: string[] }
  | { kind: 'includes-scripts'; skill: string; files: string[] };

export interface SkillPolicyInfo {
  lockedDown: boolean;
  requireSha: boolean;
  allowlistCount: number;
}

export interface SkillListItem {
  name: string;
  /** On-disk folder basename under the skills root (may differ from SKILL.md `name` for manual skills). */
  dirName?: string;
  description: string;
  scope: SkillScope;
  origin: SkillOrigin;
  /** Absolute path to the skill directory on disk. */
  path: string;
  /** True when Portato installed this skill and tracks its provenance in `skills-registry.json`. */
  managed: boolean;
  /** True for direct children of `<target>/skills/` (both managed and manual); false for external/compat/bundled. */
  canRemove: boolean;
  /** True when on-disk files diverge from the hashes recorded at install/update time. */
  modifiedLocally: boolean;
  userInvocable: boolean;
  argumentHint?: string;
  disabled: boolean;
  shadowedBy?: string;
  invocableAs?: string;
  provenance?: SkillProvenance;
}

export interface SkillsListResponse {
  scope: SkillScope;
  targetDir: string;
  projectTrusted: boolean | null;
  gitAvailable: boolean;
  agentAvailable: boolean;
  /** Reveal-in-Finder is not exposed; UI uses PathText + CopyButton. */
  canReveal: false;
  policy: SkillPolicyInfo;
  skills: SkillListItem[];
}

export interface SkillDetailResponse {
  skill: SkillListItem;
  markdown: string;
  truncated: boolean;
  files: SkillFileInfo[];
  provenance: SkillProvenance | null;
  canReveal: false;
}

export type PlanSource =
  | { kind: 'git'; input: string }
  | { kind: 'local'; path: string }
  | { kind: 'marketplace'; marketplace: string; plugin: string };

export interface PlanTarget {
  scope: SkillScope;
  project?: string;
}

export interface PlanSkillRequest {
  source: PlanSource;
  target: PlanTarget;
}

export interface PlannedSkill {
  name: string;
  description: string;
  argumentHint?: string;
  userInvocable: boolean;
  whenToUse?: string;
  files: SkillFileInfo[];
  totalBytes: number;
  hasScripts: boolean;
  /** Relative directory inside the staged source root. */
  relDir: string;
  conflict: boolean;
  conflictManaged: boolean;
}

export interface SkillPlanResponse {
  planId: string;
  expiresAt: number;
  scope: SkillScope;
  targetDir: string;
  sourceLabel: string;
  resolvedSha?: string;
  skills: PlannedSkill[];
  warnings: SkillWarning[];
}

export interface SkillInstallRequest {
  planId: string;
  selectedNames: string[];
  overwrite?: boolean;
  overwriteNames?: string[];
}

export interface SkillInstallResponse {
  installed: string[];
}

export interface SkillUpdateCandidate {
  name: string;
  origin: SkillOrigin;
  currentSha: string | null;
  latestSha: string | null;
  hasUpdate: boolean;
  modifiedLocally: boolean;
  checkError?: string;
}

export interface CheckUpdatesResponse {
  scope: SkillScope;
  targetDir: string;
  updates: SkillUpdateCandidate[];
}

export interface UpdateSkillRequest {
  scope: SkillScope;
  project?: string;
  name: string;
  dirName?: string;
  force?: boolean;
}

export interface UpdateSkillResponse {
  name: string;
  previousSha: string | null;
  resolvedSha: string | null;
  warnings: SkillWarning[];
}

export interface RemoveSkillRequest {
  scope: SkillScope;
  project?: string;
  name: string;
  dirName?: string;
}

export interface RemoveSkillResponse {
  removed: string;
}

export interface MarketplaceSourceInfo {
  name: string;
  kind: 'git' | 'local';
  url?: string;
  branch?: string | null;
  path?: string;
  description?: string;
  syncedAt?: number;
  entryCount: number;
  /** Number of CLI-installed plugins from this source, or `null` when the CLI plugin list could not be queried. */
  installedPluginCount: number | null;
}

export interface MarketplaceCatalogEntry {
  marketplace: string;
  name: string;
  description: string;
  version?: string;
  category?: string;
  tags?: string[];
  sourceKind: 'local' | 'external-git' | 'unsupported';
  sourceUrl?: string;
  sourceRef?: string;
  sourceSha?: string;
  sourceSubdir?: string;
  explicitSkillDirs?: string[];
  /** Null when not yet fetched (external git repository without a local catalog count). */
  skillCount: number | null;
  hasHooks: boolean;
  hasMcp: boolean;
  noSkillsKnown: boolean;
}

export interface MarketplacesResponse {
  agentAvailable: boolean;
  sources: MarketplaceSourceInfo[];
  entries: MarketplaceCatalogEntry[];
}
