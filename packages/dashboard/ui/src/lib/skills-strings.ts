import { DashboardApiError } from './api';
import { truncateMiddle } from './labels';
import { tildePath } from './paths';
import { SKILL_REFUSAL_REASONS, type SkillOrigin, type SkillRefusalReason, type SkillWarning } from './skills-types';

/** Words of Settings → Coding → Skills & Marketplaces. `{x}` is filled by `fill()` in `chat-strings.ts`. */
export const SKILLS = {
  section: {
    title: 'Skills',
    description: 'Standalone skills available as slash commands in Work.',
    checkUpdates: 'Check updates',
    checking: 'Checking…',
    install: 'Install skill',
  },
  scope: {
    label: 'Skill scope',
    user: 'User',
    project: 'Project',
    selectProjectLabel: 'Project folder',
    selectProjectPlaceholder: 'Choose a project folder',
    chooseFolder: 'Choose folder…',
    pickProjectTitle: 'Choose a project folder',
    pickProjectDescription: 'Pick a folder to see and install skills scoped to that project.',
    untrustedTitle: 'Project folder not trusted yet',
    untrustedBody: 'Skills here will load once you open and trust this folder in Work.',
  },
  policy: {
    lockedDown: 'Remote skill installation is locked down by marketplace policy.',
    requireSha: 'Policy requires a full commit SHA for remote installs.',
    allowlist: 'Only repositories on your marketplace allowlist can be installed.',
  },
  origin: {
    github: 'GitHub',
    git: 'Git',
    marketplace: 'Marketplace',
    local: 'Local',
    manual: 'Manual',
    agents: 'Agents',
    claude: 'Claude Code',
    cursor: 'Cursor',
    bundled: 'Built-in',
  } satisfies Record<SkillOrigin, string>,
  status: {
    update: 'Update',
    modified: 'Modified',
    shadowed: 'Shadowed',
    disabled: 'Off',
    upToDate: 'Up to date',
    updateAvailable: 'Update available',
    modifiedLocally: 'Modified locally',
  },
  list: {
    searchLabel: 'Filter skills',
    searchPlaceholder: 'Filter skills…',
    emptyTitle: 'No skills installed',
    emptyUser: 'Install a skill from a repository, local folder, or marketplace to use it in Work.',
    emptyProject: 'No skills in this project yet. Install one here to keep it scoped to this folder.',
    noMatchesTitle: 'No matching skills',
    noMatchesBody: 'No skills match "{query}".',
    clearFilter: 'Clear filter',
    loadErrorTitle: 'Could not load skills',
    tryAgain: 'Try again',
    noDescription: 'No description',
    openDetailsAria: 'View details for /{name}',
    updateButton: 'Update',
    removeButton: 'Remove',
    upToDateToast: 'All managed skills are up to date.',
    noManagedToast: 'No Portato-installed skills to check in this scope.',
    updatesFoundOne: '1 skill update available.',
    updatesFoundMany: '{n} skill updates available.',
    checkFailed: 'Could not check for skill updates.',
    checkFailedOne: 'Could not check 1 skill for updates.',
    checkFailedMany: 'Could not check {n} skills for updates.',
    updatesPartialOne: '1 skill update available; could not check {failed}.',
    updatesPartialMany: '{n} skill updates available; could not check {failed}.',
    checkErrorBadge: 'Check failed',
    updatedToast: 'Updated /{name}',
    updatedSkippedToast: 'Updated /{name} (skipped hooks or MCP servers)',
    updateFailed: 'Could not update /{name}',
    removedToast: 'Removed /{name}',
  },
  confirmUpdate: {
    title: 'Overwrite local edits to /{name}?',
    description: 'Files in this skill were changed on disk after installation. Updating will replace those edits.',
    confirmLabel: 'Overwrite and update',
    workingLabel: 'Updating…',
    successLabel: 'Updated',
    errorTitle: 'Could not update skill',
  },
  confirmRemove: {
    title: 'Remove /{name}?',
    description: 'This permanently deletes the skill folder on disk:',
    manualNotice: 'This skill was added manually. Its files cannot be recovered after removal.',
    confirmLabel: 'Remove',
    workingLabel: 'Removing…',
    successLabel: 'Removed',
    errorTitle: 'Could not remove skill',
  },
  drawer: {
    fallbackTitle: 'Skill',
    scopeUser: 'User',
    scopeProject: 'Project',
    locationTitle: 'Location',
    pathLabel: 'Path',
    provenanceTitle: 'Source',
    sourceLabel: 'From',
    marketplaceLabel: 'Marketplace',
    pluginLabel: 'Plugin',
    commitLabel: 'Commit',
    subdirLabel: 'Subfolder',
    installedLabel: 'Installed',
    updatedLabel: 'Updated',
    statusLabel: 'Status',
    skippedHooksTitle: 'Hooks and MCP servers skipped',
    skippedHooksBody: 'Portato installed skills only and skipped: {items}.',
    filesTitle: 'Files',
    scriptBadge: 'Script',
    scriptsNote:
      'Helper scripts only run if the model asks to run a command, which still goes through Work permissions.',
    markdownTitle: 'SKILL.md',
    truncatedNote: 'Preview clipped at 64 KB.',
    claudeNote: 'Loaded from Claude Code. Turn Claude Code in Work off above to hide these skills.',
    readOnlyNote: 'Read-only external skill. Edit or remove its files directly in its source folder.',
    shadowedNote: 'Shadowed by {by}.',
    loadErrorTitle: 'Could not load skill details',
    updateWarningTitle: 'Skipped hooks or MCP servers',
  },
  install: {
    titleStep1: 'Install skill',
    titleStep2: 'Review skill files',
    descStep1: 'Choose a source and where to install. Nothing is written until you review the files.',
    descStep2: 'Review the staged snapshot before installing into {target}.',
    targetLabel: 'Install to',
    tabsLabel: 'Skill source',
    tabs: {
      git: 'GitHub / Git',
      local: 'Local folder',
      marketplace: 'Marketplace',
    },
    gitLabel: 'Repository or Git URL',
    gitPlaceholder: 'owner/repo, owner/repo@ref, or git URL',
    gitHint: 'Supports owner/repo, @branch-or-sha, #subfolder, HTTPS, or SSH git URLs.',
    gitHintRequireSha: 'Policy requires a full commit SHA, like owner/repo@<40-char-sha>.',
    gitMissingTitle: 'Git not found',
    gitMissingBody: 'Git was not found on your PATH. Install git to fetch from remote repositories.',
    inspectSource: 'Check source',
    localDescription: 'Pick a skill folder containing SKILL.md or a parent folder with multiple skills.',
    localChoose: 'Choose folder…',
    localChange: 'Change folder…',
    localInspect: 'Inspect folder',
    marketplaceFilterLabel: 'Marketplace',
    marketplaceAll: 'All marketplaces',
    marketplaceSearchLabel: 'Search marketplace plugins',
    marketplaceSearchPlaceholder: 'Search plugins…',
    marketplaceEmptyTitle: 'No marketplaces configured',
    marketplaceEmptyBody: 'Add a marketplace source first to browse and install its skills.',
    marketplaceAddAction: 'Add marketplace',
    marketplaceNoMatches: 'No plugins match "{query}".',
    marketplaceNoSkills: 'No skills',
    marketplaceSkipsHooks: 'Skips hooks/MCP',
    marketplaceInspect: 'Inspect',
    marketplaceSkillCountOne: '1 skill',
    marketplaceSkillCountMany: '{n} skills',
    checkingLabel: 'Fetching and checking files…',
    cancelCheck: 'Cancel',
    back: 'Back',
    cancel: 'Cancel',
    installOne: 'Install skill',
    installMany: 'Install {n} skills',
    overwriteOne: 'Overwrite and install',
    overwriteMany: 'Overwrite and install {n} skills',
    selectedCount: '{selected} of {total} selected',
    selectAll: 'Select all',
    clearSelection: 'Clear',
    willOverwrite: 'Will overwrite',
    includesScripts: 'Includes scripts',
    skippedHooksTitle: 'Hooks and MCP servers will be skipped',
    skippedHooksBody:
      'Portato skips hooks and MCP servers in skills-only mode ({items}). Skills that depend on them may not work fully.',
    skippedReservedTitle: 'Reserved skill names will be skipped',
    skippedReservedBody:
      'Portato skipped reserved built-in or bundled skill names ({items}). You can still install the other skills below.',
    scriptsPreviewNote:
      'Helper scripts are included. They only run if the model invokes a shell command through Work permissions.',
    filesToggleOne: '1 file',
    filesToggleMany: '{n} files',
    overwriteTitle: 'Existing skills will be replaced',
    overwriteNotice: 'One or more selected skills already exist in this folder. Installing will replace them.',
    postPreviewConflict:
      'A selected skill appeared in the target folder after preview. Go back and inspect the source again to review and overwrite it.',
    installedToastOne: 'Installed /{name}',
    installedToastMany: 'Installed {n} skills',
    errorTitle: 'Could not inspect source',
    installErrorTitle: 'Could not install skill',
    pickProjectFirst: 'Choose a project folder above before inspecting a source.',
  },
  marketplaces: {
    title: 'Marketplaces',
    description: 'Plugin catalogs you can browse and install skills from.',
    addButton: 'Add marketplace',
    browseButton: 'Browse',
    refreshButton: 'Refresh',
    refreshAria: 'Refresh {name}',
    removeButton: 'Remove',
    emptyTitle: 'No marketplaces configured',
    emptyBody: 'Add a marketplace repository or local folder to browse skills.',
    loadErrorTitle: 'Could not load marketplaces',
    agentUnavailable: 'The coding agent binary is not available, so marketplaces cannot be managed right now.',
    entryCountOne: '1 plugin',
    entryCountMany: '{n} plugins',
    synced: 'synced {when}',
    refreshedToast: 'Refreshed {name}',
    refreshFailed: 'Could not refresh {name}',
    addedToast: 'Added marketplace',
    removedToast: 'Removed {name}',
    addDialogTitle: 'Add marketplace',
    addDialogDesc: 'Enter a repository (owner/repo or URL) or choose a local folder.',
    addInputLabel: 'Marketplace source',
    addInputPlaceholder: 'owner/repo, HTTPS, or SSH git URL',
    addChooseFolder: 'Choose folder…',
    addConfirm: 'Add marketplace',
    addWorking: 'Adding marketplace…',
    addErrorTitle: 'Could not add marketplace',
    confirmRemoveTitle: 'Remove {name}?',
    confirmRemoveDesc:
      'Removes this marketplace from your config. Standalone skills already installed in .mlx-agent/skills/ stay on disk.',
    confirmRemovePluginsNotice: '{n} CLI-installed plugin(s) from this marketplace will also be removed.',
    removePluginsUnknown:
      'Could not check installed CLI plugins for this marketplace. Removing it will also uninstall any CLI plugins from this source. Standalone skills in .mlx-agent/skills/ stay on disk.',
    confirmRemoveLabel: 'Remove',
    confirmRemoveWorking: 'Removing…',
    confirmRemoveSuccess: 'Removed',
    confirmRemoveError: 'Could not remove marketplace',
  },
  refusals: {
    [SKILL_REFUSAL_REASONS.noSkillsFound]: 'No valid SKILL.md folders were found in this source.',
    [SKILL_REFUSAL_REASONS.invalidSource]: 'Enter a valid repository, URL, or local folder and try again.',
    [SKILL_REFUSAL_REASONS.gitUnavailable]: 'Git was not found on your PATH. Install git to fetch from repositories.',
    [SKILL_REFUSAL_REASONS.fetchFailed]: 'Could not fetch that repository. Check the URL, branch, and connection.',
    [SKILL_REFUSAL_REASONS.policyBlocked]: 'Blocked by your marketplace policy.',
    [SKILL_REFUSAL_REASONS.requireSha]: 'Policy requires a full commit SHA (for example, owner/repo@<40-char-sha>).',
    [SKILL_REFUSAL_REASONS.planExpired]: 'This preview expired or its staged files changed. Inspect the source again.',
    [SKILL_REFUSAL_REASONS.conflict]: 'A skill with this name already exists in the target folder.',
    [SKILL_REFUSAL_REASONS.localEdits]: 'This skill has local edits. Confirm overwrite to replace your changes.',
    [SKILL_REFUSAL_REASONS.symlinkBlocked]: 'Symbolic links are not allowed in installed skills.',
    [SKILL_REFUSAL_REASONS.tooLarge]: 'This skill exceeds the file count or size limit.',
    [SKILL_REFUSAL_REASONS.invalidSkill]: 'SKILL.md is missing required fields or uses an invalid skill name.',
    [SKILL_REFUSAL_REASONS.notManaged]: 'Only skills installed by Portato can be updated automatically.',
    [SKILL_REFUSAL_REASONS.sourceMissing]: 'The original source could not be found.',
    [SKILL_REFUSAL_REASONS.agentUnavailable]: 'The coding agent binary is not available right now.',
    [SKILL_REFUSAL_REASONS.aborted]: 'Operation cancelled.',
    [SKILL_REFUSAL_REASONS.cwdInvalid]: 'Choose a valid project folder (not your home directory or system folders).',
  } satisfies Record<SkillRefusalReason, string>,
} as const;

const REFUSAL_MAP: Readonly<Record<string, string>> = SKILLS.refusals;

/** Maps a backend refusal reason or error to a clean, user-friendly sentence. */
export function refusalMessage(err: unknown, fallback: string): string {
  if (err instanceof DashboardApiError) {
    if (err.reason !== undefined && Object.hasOwn(REFUSAL_MAP, err.reason)) {
      return REFUSAL_MAP[err.reason];
    }
    const msg = err.message.trim();
    return msg !== '' ? msg : fallback;
  }
  if (err instanceof Error && err.message.trim() !== '') return err.message;
  return fallback;
}

/** Maps a per-skill update check error (refusal code or plain message) to a user-friendly tooltip. */
export function checkErrorMessage(reason: string): string {
  if (Object.hasOwn(REFUSAL_MAP, reason)) return REFUSAL_MAP[reason];
  const trimmed = reason.trim();
  return trimmed !== '' ? trimmed : SKILLS.list.checkFailed;
}

/** First 7 characters of a commit SHA, or empty string when absent. */
export function shortSha(sha: string | null | undefined): string {
  if (sha === null || sha === undefined || sha === '') return '';
  return sha.slice(0, 7);
}

/** Compact label for a project folder dropdown (`~/workspace/my-app`, truncated cleanly in the middle). */
export function folderLabel(path: string, home: string | null, maxChars = 36): string {
  return truncateMiddle(tildePath(path, home), maxChars);
}

/** Extract skipped hooks/MCP file names from a warnings array, or empty array. */
export function skippedHooksFromWarnings(warnings: readonly SkillWarning[]): string[] {
  const out: string[] = [];
  for (const warning of warnings) {
    if (warning.kind === 'skipped-hooks-or-mcp') {
      for (const item of warning.skipped) {
        if (!out.includes(item)) out.push(item);
      }
    }
  }
  return out;
}

/** Extract skipped reserved skill names from a warnings array, or empty array. */
export function skippedReservedFromWarnings(warnings: readonly SkillWarning[]): string[] {
  const out: string[] = [];
  for (const warning of warnings) {
    if (warning.kind === 'skipped-reserved-skills') {
      for (const item of warning.skipped) {
        if (!out.includes(item)) out.push(item);
      }
    }
  }
  return out;
}
