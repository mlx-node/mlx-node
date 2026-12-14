import { ChevronRight, FolderOpen, Plus, RefreshCw, SearchX } from 'lucide-react';
import { type ReactElement, useEffect, useMemo, useRef, useState } from 'react';

import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Alert } from '../../components/arc/alert/alert';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { SearchField } from '../../components/arc/search-field/search-field';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Select } from '../../components/arc/select/select';
import { DashboardApiError, mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration } from '../../lib/connection';
import { useHomeDir } from '../../lib/home-dir';
import { pickFolder } from '../../lib/pick-folder';
import {
  checkErrorMessage,
  folderLabel,
  refusalMessage,
  SKILLS,
  skippedHooksFromWarnings,
} from '../../lib/skills-strings';
import {
  SKILL_REFUSAL_REASONS,
  type CheckUpdatesResponse,
  type RemoveSkillRequest,
  type RemoveSkillResponse,
  type SkillListItem,
  type SkillPolicyInfo,
  type SkillScope,
  type SkillsListResponse,
  type SkillUpdateCandidate,
  type UpdateSkillRequest,
  type UpdateSkillResponse,
} from '../../lib/skills-types';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import settingsStyles from './settings.module.css';
import { originBadgeProps, SkillDrawer } from './skill-drawer';
import styles from './skills.module.css';

const CHECK_UPDATES_TIMEOUT_MS = 120_000;
const UPDATE_TIMEOUT_MS = 120_000;
const SKELETON_ROWS = 3;

export interface SkillsSectionProps {
  scope: SkillScope;
  onScopeChange: (scope: SkillScope) => void;
  selectedProject: string | null;
  onProjectChange: (project: string) => void;
  recentProjects: readonly string[];
  claudeCodeVersion: number;
  refreshVersion: number;
  onOpenInstall: () => void;
  onMetaChange?: (meta: { gitAvailable: boolean; policy: SkillPolicyInfo }) => void;
}

function matchesSkill(skill: SkillListItem, needle: string): boolean {
  if (needle === '') return true;
  if (skill.name.toLowerCase().includes(needle)) return true;
  if (skill.description.toLowerCase().includes(needle)) return true;
  if (SKILLS.origin[skill.origin].toLowerCase().includes(needle)) return true;
  return false;
}

function managedSkillKey(skill: SkillListItem): string | null {
  return skill.managed ? (skill.dirName ?? skill.name) : null;
}

export function SkillRow(props: {
  skill: SkillListItem;
  managedKey: string | null;
  scope: SkillScope;
  project: string | null;
  candidate?: SkillUpdateCandidate;
  updating: boolean;
  forceConfirmOpen: boolean;
  needsForceConfirm: boolean;
  onOpenDetails: () => void;
  onDirectUpdate: () => void;
  onForceConfirmOpenChange: (open: boolean) => void;
  onForceUpdate: () => Promise<UpdateSkillResponse>;
  onForceUpdateDone: (res: UpdateSkillResponse) => void;
  onRemoved: () => void;
}): ReactElement {
  const { skill, managedKey, scope, project, candidate } = props;
  const hasUpdate = candidate?.hasUpdate === true;
  const checkError = candidate?.checkError;
  const requireForce = skill.modifiedLocally || props.needsForceConfirm;
  const pendingForce = useRef<UpdateSkillResponse | null>(null);
  const mountedConnection = useRef(getConnectionGeneration()).current;

  const handleRemoveConfirm = async (): Promise<void> => {
    if (getConnectionGeneration() !== mountedConnection) {
      throw new DashboardApiError(409, 'E_CONFLICT', 'Connection changed.', SKILL_REFUSAL_REASONS.aborted);
    }
    const body: RemoveSkillRequest = {
      scope,
      ...(scope === 'project' && project !== null ? { project } : {}),
      name: skill.name,
      ...(skill.dirName === undefined ? {} : { dirName: skill.dirName }),
    };
    await mutate<RemoveSkillResponse>('DELETE', '/skills', body);
  };

  return (
    <li className={styles.skillRow}>
      <button
        type="button"
        className={styles.skillTrigger}
        aria-label={fill(SKILLS.list.openDetailsAria, { name: skill.name })}
        onClick={props.onOpenDetails}
      >
        <span className={styles.skillHeader}>
          <span className={styles.skillName}>/{skill.name}</span>
          <Badge size="sm" {...originBadgeProps(skill.origin)}>
            {SKILLS.origin[skill.origin]}
          </Badge>
          {hasUpdate ? (
            <Badge tone="warning" size="sm">
              {SKILLS.status.update}
            </Badge>
          ) : null}
          {checkError !== undefined ? (
            <Badge tone="warning" size="sm" title={checkErrorMessage(checkError)}>
              {SKILLS.list.checkErrorBadge}
            </Badge>
          ) : null}
          {skill.modifiedLocally ? (
            <Badge tone="warning" size="sm">
              {SKILLS.status.modified}
            </Badge>
          ) : null}
          {skill.shadowedBy !== undefined ? (
            <Badge tone="info" size="sm">
              {SKILLS.status.shadowed}
            </Badge>
          ) : null}
          {skill.disabled ? (
            <Badge tone="neutral" size="sm">
              {SKILLS.status.disabled}
            </Badge>
          ) : null}
        </span>
        <span className={styles.skillDesc}>{skill.description || SKILLS.list.noDescription}</span>
      </button>

      <div className={styles.rowActions}>
        {hasUpdate && managedKey !== null ? (
          requireForce ? (
            <ConfirmPopover
              tone="neutral"
              align="end"
              open={props.forceConfirmOpen}
              onOpenChange={props.onForceConfirmOpenChange}
              trigger={{ kind: 'button', label: SKILLS.list.updateButton, variant: 'secondary', size: 'sm' }}
              title={fill(SKILLS.confirmUpdate.title, { name: managedKey })}
              description={SKILLS.confirmUpdate.description}
              confirmLabel={SKILLS.confirmUpdate.confirmLabel}
              workingLabel={SKILLS.confirmUpdate.workingLabel}
              successLabel={SKILLS.confirmUpdate.successLabel}
              errorTitle={SKILLS.confirmUpdate.errorTitle}
              onConfirm={async () => {
                pendingForce.current = await props.onForceUpdate();
              }}
              onDone={() => {
                const res = pendingForce.current;
                pendingForce.current = null;
                if (res !== null) props.onForceUpdateDone(res);
              }}
            />
          ) : (
            <Button type="button" variant="secondary" size="sm" loading={props.updating} onClick={props.onDirectUpdate}>
              {SKILLS.list.updateButton}
            </Button>
          )
        ) : null}

        {skill.canRemove ? (
          <ConfirmPopover
            tone="danger"
            align="end"
            trigger={{ kind: 'button', label: SKILLS.list.removeButton, variant: 'ghost', size: 'sm' }}
            title={fill(SKILLS.confirmRemove.title, { name: skill.name })}
            description={
              <>
                <span>{SKILLS.confirmRemove.description}</span>
                <span className={styles.confirmPath}>
                  <PathText path={skill.path} wrap />
                </span>
              </>
            }
            notice={skill.origin === 'manual' ? SKILLS.confirmRemove.manualNotice : undefined}
            confirmLabel={SKILLS.confirmRemove.confirmLabel}
            workingLabel={SKILLS.confirmRemove.workingLabel}
            successLabel={SKILLS.confirmRemove.successLabel}
            errorTitle={SKILLS.confirmRemove.errorTitle}
            onConfirm={handleRemoveConfirm}
            onDone={props.onRemoved}
          />
        ) : null}

        <ChevronRight size={14} strokeWidth={1.75} aria-hidden="true" className={styles.chevron} />
      </div>
    </li>
  );
}

function ScopeHeaderControls(props: {
  scope: SkillScope;
  onScopeChange: (scope: SkillScope) => void;
  selectedProject: string | null;
  onProjectChange: (project: string) => void;
  recentProjects: readonly string[];
  targetDir?: string;
}): ReactElement {
  const home = useHomeDir();
  const scopeOptions: Segment[] = [
    { value: 'user', label: SKILLS.scope.user },
    { value: 'project', label: SKILLS.scope.project },
  ];

  const projectList = useMemo(() => {
    const out: string[] = [];
    if (props.selectedProject !== null && props.selectedProject !== '') out.push(props.selectedProject);
    for (const folder of props.recentProjects) {
      if (!out.includes(folder)) out.push(folder);
    }
    return out;
  }, [props.selectedProject, props.recentProjects]);

  const projectOptions = useMemo(
    () => projectList.map((folder) => ({ value: folder, label: folderLabel(folder, home) })),
    [projectList, home],
  );

  const handleChooseProject = async (): Promise<void> => {
    const picked = await pickFolder('work');
    if (picked !== null) props.onProjectChange(picked);
  };

  return (
    <>
      <div className={styles.scopeBar}>
        <SegmentedControl
          label={SKILLS.scope.label}
          options={scopeOptions}
          value={props.scope}
          onValueChange={(next) => {
            if (next === 'user' || next === 'project') props.onScopeChange(next);
          }}
        />
        {props.scope === 'project' ? (
          <div className={styles.projectPicker}>
            {projectOptions.length > 0 ? (
              <CompactField className={styles.projectSelect}>
                <Select
                  label={SKILLS.scope.selectProjectLabel}
                  placeholder={SKILLS.scope.selectProjectPlaceholder}
                  options={projectOptions}
                  value={props.selectedProject ?? ''}
                  onValueChange={props.onProjectChange}
                  menuWidth="content"
                />
              </CompactField>
            ) : null}
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => {
                void handleChooseProject();
              }}
            >
              <FolderOpen size={14} strokeWidth={1.75} aria-hidden="true" />
              {SKILLS.scope.chooseFolder}
            </Button>
          </div>
        ) : null}
      </div>
      {props.targetDir !== undefined ? (
        <div className={styles.targetLine}>
          <PathText path={props.targetDir} keepEnd />
        </div>
      ) : null}
    </>
  );
}

/** Loaded scope view (always has a valid `/skills?...` API path). */
function SkillsSectionLoaded(props: SkillsSectionProps & { listPath: string }): ReactElement {
  const { scope, selectedProject, listPath, claudeCodeVersion, refreshVersion, onMetaChange } = props;
  const list = useJson<SkillsListResponse>(listPath);
  const { reload } = list;

  const [query, setQuery] = useState('');
  const [selectedSkill, setSelectedSkill] = useState<SkillListItem | null>(null);
  const [checkingUpdates, setCheckingUpdates] = useState(false);
  const [updatesByName, setUpdatesByName] = useState<Map<string, SkillUpdateCandidate>>(() => new Map());
  const [updatingName, setUpdatingName] = useState<string | null>(null);
  const [forceUpdateSkill, setForceUpdateSkill] = useState<string | null>(null);
  const [forcePopoverSkill, setForcePopoverSkill] = useState<string | null>(null);
  const sectionConnection = useRef(getConnectionGeneration()).current;
  const checkSeq = useRef(0);

  // Clear transient per-scope state when switching scope or project.
  useEffect(() => {
    checkSeq.current += 1;
    setCheckingUpdates(false);
    setQuery('');
    setSelectedSkill(null);
    setUpdatesByName(new Map());
    setForceUpdateSkill(null);
    setForcePopoverSkill(null);
  }, [listPath]);

  // Reload skills when Claude Code in Work is toggled or a skill is installed.
  const seenClaude = useRef(claudeCodeVersion);
  useEffect(() => {
    if (seenClaude.current === claudeCodeVersion) return;
    seenClaude.current = claudeCodeVersion;
    reload();
  }, [claudeCodeVersion, reload]);

  const seenRefresh = useRef(refreshVersion);
  useEffect(() => {
    if (seenRefresh.current === refreshVersion) return;
    seenRefresh.current = refreshVersion;
    reload();
  }, [refreshVersion, reload]);

  // Share `gitAvailable` and `policy` with the install dialog.
  useEffect(() => {
    if (list.data !== undefined && onMetaChange !== undefined) {
      onMetaChange({ gitAvailable: list.data.gitAvailable, policy: list.data.policy });
    }
  }, [list.data, onMetaChange]);

  const skills = list.data?.skills ?? [];
  const filteredSkills = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return skills.filter((skill) => matchesSkill(skill, needle));
  }, [skills, query]);

  const drawerSkill = useMemo(() => {
    if (selectedSkill === null) return null;
    return skills.find((item) => item.path === selectedSkill.path) ?? selectedSkill;
  }, [selectedSkill, skills]);
  const drawerManagedKey = drawerSkill === null ? null : managedSkillKey(drawerSkill);

  const handleCheckUpdates = async (): Promise<void> => {
    if (checkingUpdates) return;
    const seq = checkSeq.current + 1;
    checkSeq.current = seq;
    setCheckingUpdates(true);
    try {
      const res = await mutate<CheckUpdatesResponse>(
        'POST',
        '/skills/check-updates',
        scope === 'project' && selectedProject !== null ? { scope, project: selectedProject } : { scope: 'user' },
        { timeoutMs: CHECK_UPDATES_TIMEOUT_MS },
      );
      if (checkSeq.current !== seq) return;
      const nextMap = new Map<string, SkillUpdateCandidate>();
      let updateCount = 0;
      let failedCount = 0;
      for (const item of res.updates) {
        nextMap.set(item.name, item);
        if (item.hasUpdate) updateCount += 1;
        if (item.checkError !== undefined) failedCount += 1;
      }
      setUpdatesByName(nextMap);
      if (res.updates.length === 0) {
        toast.info(SKILLS.list.noManagedToast);
      } else if (updateCount === 0 && failedCount === 0) {
        toast.info(SKILLS.list.upToDateToast);
      } else if (updateCount === 0 && failedCount > 0) {
        toast.warning(
          failedCount === 1
            ? SKILLS.list.checkFailedOne
            : fill(SKILLS.list.checkFailedMany, { n: String(failedCount) }),
        );
      } else if (updateCount > 0 && failedCount > 0) {
        toast.warning(
          updateCount === 1
            ? fill(SKILLS.list.updatesPartialOne, { failed: String(failedCount) })
            : fill(SKILLS.list.updatesPartialMany, { n: String(updateCount), failed: String(failedCount) }),
        );
      } else if (updateCount === 1) {
        toast.info(SKILLS.list.updatesFoundOne);
      } else {
        toast.info(fill(SKILLS.list.updatesFoundMany, { n: String(updateCount) }));
      }
    } catch (err: unknown) {
      if (checkSeq.current !== seq) return;
      toast.error(refusalMessage(err, SKILLS.list.checkFailed));
    } finally {
      if (checkSeq.current === seq) setCheckingUpdates(false);
    }
  };

  const applyUpdateSuccess = (name: string, res: UpdateSkillResponse): void => {
    const skipped = skippedHooksFromWarnings(res.warnings);
    if (skipped.length > 0) {
      toast.warning(fill(SKILLS.list.updatedSkippedToast, { name }));
    } else {
      toast.success(fill(SKILLS.list.updatedToast, { name }));
    }
    setUpdatesByName((current) => {
      const next = new Map(current);
      next.delete(name);
      return next;
    });
    if (forceUpdateSkill === name) setForceUpdateSkill(null);
    if (forcePopoverSkill === name) setForcePopoverSkill(null);
    reload();
  };

  const runUpdate = async (skill: SkillListItem, managedKey: string, force: boolean): Promise<UpdateSkillResponse> => {
    if (getConnectionGeneration() !== sectionConnection) {
      throw new DashboardApiError(409, 'E_CONFLICT', 'Connection changed.', SKILL_REFUSAL_REASONS.aborted);
    }
    const body: UpdateSkillRequest = {
      scope,
      ...(scope === 'project' && selectedProject !== null ? { project: selectedProject } : {}),
      name: managedKey,
      ...(skill.dirName === undefined ? {} : { dirName: skill.dirName }),
      ...(force ? { force: true } : {}),
    };
    return mutate<UpdateSkillResponse>('POST', '/skills/update', body, { timeoutMs: UPDATE_TIMEOUT_MS });
  };

  const handleDirectUpdate = async (skill: SkillListItem): Promise<void> => {
    const managedKey = managedSkillKey(skill);
    if (managedKey === null || updatingName !== null) return;
    setUpdatingName(managedKey);
    try {
      const res = await runUpdate(skill, managedKey, false);
      applyUpdateSuccess(managedKey, res);
    } catch (err: unknown) {
      if (err instanceof DashboardApiError && err.reason === SKILL_REFUSAL_REASONS.localEdits) {
        setForceUpdateSkill(managedKey);
        setForcePopoverSkill(managedKey);
      } else {
        toast.error(refusalMessage(err, fill(SKILLS.list.updateFailed, { name: managedKey })));
      }
    } finally {
      setUpdatingName(null);
    }
  };

  const handleForceUpdate = async (skill: SkillListItem): Promise<UpdateSkillResponse> => {
    const managedKey = managedSkillKey(skill) ?? skill.name;
    return runUpdate(skill, managedKey, true);
  };

  const policy = list.data?.policy;
  const policyNotes: string[] = [];
  if (policy !== undefined) {
    if (policy.lockedDown) policyNotes.push(SKILLS.policy.lockedDown);
    if (policy.requireSha) policyNotes.push(SKILLS.policy.requireSha);
    if (policy.allowlistCount > 0) policyNotes.push(SKILLS.policy.allowlist);
  }
  const untrusted = scope === 'project' && list.data?.projectTrusted === false;
  const hasNotices = untrusted || policyNotes.length > 0;

  return (
    <PageSection
      title={SKILLS.section.title}
      description={SKILLS.section.description}
      actions={
        <div className={styles.headActions}>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            loading={checkingUpdates}
            disabled={list.loading}
            onClick={() => {
              void handleCheckUpdates();
            }}
          >
            <RefreshCw size={14} strokeWidth={1.75} aria-hidden="true" />
            {checkingUpdates ? SKILLS.section.checking : SKILLS.section.checkUpdates}
          </Button>
          <Button type="button" variant="primary" size="sm" onClick={props.onOpenInstall}>
            <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
            {SKILLS.section.install}
          </Button>
        </div>
      }
    >
      <div className={settingsStyles.group}>
        <ScopeHeaderControls
          scope={scope}
          onScopeChange={props.onScopeChange}
          selectedProject={selectedProject}
          onProjectChange={props.onProjectChange}
          recentProjects={props.recentProjects}
          targetDir={list.data?.targetDir}
        />

        {hasNotices ? (
          <div className={styles.notices}>
            {untrusted ? (
              <Alert tone="info" title={SKILLS.scope.untrustedTitle}>
                {SKILLS.scope.untrustedBody}
              </Alert>
            ) : null}
            {policyNotes.length > 0 ? <p className={styles.policyNote}>{policyNotes.join(' ')}</p> : null}
          </div>
        ) : null}

        {list.loading ? (
          <div className={styles.list} aria-busy="true">
            {Array.from({ length: SKELETON_ROWS }, (_, index) => (
              <div key={index} className={styles.loadingRow}>
                <div className={styles.loadingLines}>
                  <Placeholder width={`${32 + ((index * 15) % 24)}%`} />
                  <Placeholder width={`${56 + ((index * 19) % 30)}%`} />
                </div>
                <Placeholder width={64} height={26} radius="control" />
              </div>
            ))}
          </div>
        ) : list.error !== undefined && list.data === undefined ? (
          <div className={styles.pad}>
            <Alert tone="danger" title={SKILLS.list.loadErrorTitle}>
              <span className={styles.errorBody}>
                <span>{refusalMessage(list.error, SKILLS.list.loadErrorTitle)}</span>
                <Button type="button" variant="secondary" size="sm" onClick={reload}>
                  {SKILLS.list.tryAgain}
                </Button>
              </span>
            </Alert>
          </div>
        ) : skills.length === 0 ? (
          <div className={styles.list}>
            <EmptyState
              title={SKILLS.list.emptyTitle}
              description={scope === 'user' ? SKILLS.list.emptyUser : SKILLS.list.emptyProject}
              action={
                <Button type="button" variant="secondary" size="sm" onClick={props.onOpenInstall}>
                  <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
                  {SKILLS.section.install}
                </Button>
              }
            />
          </div>
        ) : (
          <>
            <div className={styles.searchBar}>
              <CompactField className={styles.searchField}>
                <SearchField
                  label={SKILLS.list.searchLabel}
                  placeholder={SKILLS.list.searchPlaceholder}
                  value={query}
                  onValueChange={setQuery}
                />
              </CompactField>
            </div>
            {filteredSkills.length === 0 ? (
              <div className={styles.list}>
                <EmptyState
                  icon={<SearchX size={24} strokeWidth={1.5} />}
                  title={SKILLS.list.noMatchesTitle}
                  description={fill(SKILLS.list.noMatchesBody, { query: query.trim() })}
                  action={
                    <Button type="button" variant="secondary" size="sm" onClick={() => setQuery('')}>
                      {SKILLS.list.clearFilter}
                    </Button>
                  }
                />
              </div>
            ) : (
              <ul className={styles.list}>
                {filteredSkills.map((skill) => {
                  const managedKey = managedSkillKey(skill);
                  return (
                    <SkillRow
                      key={`${skill.scope}:${skill.dirName ?? skill.path}:${skill.name}`}
                      skill={skill}
                      managedKey={managedKey}
                      scope={scope}
                      project={selectedProject}
                      candidate={managedKey !== null ? updatesByName.get(managedKey) : undefined}
                      updating={managedKey !== null && updatingName === managedKey}
                      needsForceConfirm={managedKey !== null && forceUpdateSkill === managedKey}
                      forceConfirmOpen={managedKey !== null && forcePopoverSkill === managedKey}
                      onOpenDetails={() => setSelectedSkill(skill)}
                      onDirectUpdate={() => {
                        void handleDirectUpdate(skill);
                      }}
                      onForceConfirmOpenChange={(open) => {
                        setForcePopoverSkill(open ? managedKey : null);
                      }}
                      onForceUpdate={() => handleForceUpdate(skill)}
                      onForceUpdateDone={(res) => {
                        if (managedKey !== null) applyUpdateSuccess(managedKey, res);
                      }}
                      onRemoved={() => {
                        toast.success(fill(SKILLS.list.removedToast, { name: skill.name }));
                        if (selectedSkill?.path === skill.path) setSelectedSkill(null);
                        reload();
                      }}
                    />
                  );
                })}
              </ul>
            )}
          </>
        )}
      </div>

      <SkillDrawer
        skill={drawerSkill}
        dirName={drawerSkill?.dirName}
        scope={scope}
        project={scope === 'project' ? (selectedProject ?? undefined) : undefined}
        updateCandidate={drawerManagedKey !== null ? updatesByName.get(drawerManagedKey) : undefined}
        onClose={() => setSelectedSkill(null)}
        onUpdated={(name) => {
          setUpdatesByName((current) => {
            const next = new Map(current);
            next.delete(name);
            return next;
          });
          if (forceUpdateSkill === name) setForceUpdateSkill(null);
          if (forcePopoverSkill === name) setForcePopoverSkill(null);
          reload();
        }}
        onRemoved={() => {
          setSelectedSkill(null);
          reload();
        }}
      />
    </PageSection>
  );
}

/** Settings → Coding → Skills: manages User-wide and Per-project standalone skills. */
export function SkillsSection(props: SkillsSectionProps): ReactElement {
  const { scope, selectedProject } = props;

  if (scope === 'project' && (selectedProject === null || selectedProject.trim() === '')) {
    const handlePick = async (): Promise<void> => {
      const picked = await pickFolder('work');
      if (picked !== null) props.onProjectChange(picked);
    };
    return (
      <PageSection
        title={SKILLS.section.title}
        description={SKILLS.section.description}
        actions={
          <div className={styles.headActions}>
            <Button type="button" variant="secondary" size="sm" disabled>
              <RefreshCw size={14} strokeWidth={1.75} aria-hidden="true" />
              {SKILLS.section.checkUpdates}
            </Button>
            <Button type="button" variant="primary" size="sm" onClick={props.onOpenInstall}>
              <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
              {SKILLS.section.install}
            </Button>
          </div>
        }
      >
        <div className={settingsStyles.group}>
          <ScopeHeaderControls
            scope={scope}
            onScopeChange={props.onScopeChange}
            selectedProject={selectedProject}
            onProjectChange={props.onProjectChange}
            recentProjects={props.recentProjects}
          />
          <div className={styles.list}>
            <EmptyState
              icon={<FolderOpen size={24} strokeWidth={1.5} />}
              title={SKILLS.scope.pickProjectTitle}
              description={SKILLS.scope.pickProjectDescription}
              action={
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    void handlePick();
                  }}
                >
                  <FolderOpen size={14} strokeWidth={1.75} aria-hidden="true" />
                  {SKILLS.scope.chooseFolder}
                </Button>
              }
            />
          </div>
        </div>
      </PageSection>
    );
  }

  const listPath =
    scope === 'user' ? '/skills?scope=user' : `/skills?scope=project&project=${encodeURIComponent(selectedProject!)}`;

  return <SkillsSectionLoaded {...props} listPath={listPath} />;
}
