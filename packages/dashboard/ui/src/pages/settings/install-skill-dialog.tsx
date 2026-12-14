import { FolderOpen } from 'lucide-react';
import { type FormEvent, type ReactElement, useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { Disclosure } from '../../components/arc-x/disclosure/disclosure';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { MorphLoader } from '../../components/arc-x/morph-loader/morph-loader';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Alert } from '../../components/arc/alert/alert';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { Input } from '../../components/arc/input/input';
import { SearchField } from '../../components/arc/search-field/search-field';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Select } from '../../components/arc/select/select';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../../components/arc/tabs/tabs';
import { DashboardApiError, mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { formatBytes } from '../../lib/format';
import { useHomeDir } from '../../lib/home-dir';
import { tildePath } from '../../lib/paths';
import { pickFolder } from '../../lib/pick-folder';
import {
  folderLabel,
  refusalMessage,
  shortSha,
  SKILLS,
  skippedHooksFromWarnings,
  skippedReservedFromWarnings,
} from '../../lib/skills-strings';
import {
  SKILL_REFUSAL_REASONS,
  type MarketplaceCatalogEntry,
  type MarketplacesResponse,
  type PlannedSkill,
  type PlanSource,
  type SkillInstallRequest,
  type SkillInstallResponse,
  type SkillPlanResponse,
  type SkillPolicyInfo,
  type SkillScope,
} from '../../lib/skills-types';
import { toast } from '../../lib/toast';
import styles from './skills.module.css';

export type InstallSourceTab = 'git' | 'local' | 'marketplace';

const ALL_MARKETPLACES = '__all__';
const PLAN_TIMEOUT_MS = 120_000;
const INSTALL_TIMEOUT_MS = 60_000;

export interface InstallSkillDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialScope: SkillScope;
  initialProject: string | null;
  recentProjects: readonly string[];
  initialTab?: InstallSourceTab;
  initialMarketplace?: string;
  marketplaces: MarketplacesResponse | undefined;
  policy: SkillPolicyInfo;
  gitAvailable: boolean;
  onOpenAddMarketplace?: () => void;
  onRememberProject?: (path: string) => void;
  onInstalled: (scope: SkillScope, project: string | null) => void;
}

function matchesEntry(entry: MarketplaceCatalogEntry, needle: string): boolean {
  if (needle === '') return true;
  if (entry.name.toLowerCase().includes(needle)) return true;
  if (entry.description.toLowerCase().includes(needle)) return true;
  if (entry.marketplace.toLowerCase().includes(needle)) return true;
  if (entry.category !== undefined && entry.category.toLowerCase().includes(needle)) return true;
  if (entry.tags !== undefined && entry.tags.some((tag) => tag.toLowerCase().includes(needle))) return true;
  return false;
}

function PlannedSkillFiles({ skill }: { skill: PlannedSkill }): ReactElement {
  return (
    <ul className={styles.fileList}>
      {skill.files.map((file) => (
        <li key={file.path} className={styles.fileRow}>
          <span className={styles.fileLeft}>
            <span className={styles.filePath} title={file.path}>
              {file.path}
            </span>
            {file.isScript ? (
              <Badge tone="warning" size="sm">
                {SKILLS.drawer.scriptBadge}
              </Badge>
            ) : null}
          </span>
          <span className={styles.fileBytes}>{formatBytes(file.bytes)}</span>
        </li>
      ))}
    </ul>
  );
}

/** The top of the review step: where the skills come from, the commit they were read at, and where they go. */
export function PlanSummary({
  plan,
}: {
  plan: Pick<SkillPlanResponse, 'sourceLabel' | 'resolvedSha' | 'targetDir'>;
}): ReactElement {
  return (
    <div className={styles.planSummary}>
      <div className={styles.planSourceRow}>
        <span className={styles.planSource}>{plan.sourceLabel}</span>
        {plan.resolvedSha !== undefined && plan.resolvedSha !== '' ? (
          <Badge tone="neutral" size="sm">
            {shortSha(plan.resolvedSha)}
          </Badge>
        ) : null}
      </div>
      <div className={styles.planDest}>
        <PathText path={plan.targetDir} keepEnd />
      </div>
    </div>
  );
}

/** One skill of a source with several: its box to pick it, what it is, and its files under a disclosure. */
export function PlannedSkillCard(props: {
  skill: PlannedSkill;
  checked: boolean;
  disabled: boolean;
  onToggle: () => void;
}): ReactElement {
  const { skill } = props;
  const filesLabel =
    skill.files.length === 1
      ? SKILLS.install.filesToggleOne
      : fill(SKILLS.install.filesToggleMany, { n: skill.files.length });
  return (
    <div className={styles.previewCard}>
      <label className={styles.checkLabel}>
        <input
          type="checkbox"
          className={styles.checkbox}
          checked={props.checked}
          disabled={props.disabled}
          onChange={props.onToggle}
        />
        <span className={styles.previewInfo}>
          <span className={styles.skillHeader}>
            <span className={styles.skillName}>/{skill.name}</span>
            {skill.conflict ? (
              <Badge tone="warning" size="sm">
                {SKILLS.install.willOverwrite}
              </Badge>
            ) : null}
            {skill.hasScripts ? (
              <Badge tone="warning" size="sm">
                {SKILLS.install.includesScripts}
              </Badge>
            ) : null}
          </span>
          {skill.description !== '' ? <span className={styles.previewDesc}>{skill.description}</span> : null}
        </span>
      </label>
      <Disclosure title={filesLabel} meta={formatBytes(skill.totalBytes)}>
        <PlannedSkillFiles skill={skill} />
      </Disclosure>
    </div>
  );
}

/** Two-step skill installer: choose source & target (Step 1) → review staged files & commit (Step 2). */
export function InstallSkillDialog(props: InstallSkillDialogProps): ReactElement {
  const { open, onOpenChange } = props;
  const home = useHomeDir();

  const [scope, setScope] = useState<SkillScope>(props.initialScope);
  const [project, setProject] = useState<string | null>(props.initialProject ?? props.recentProjects[0] ?? null);
  const [tab, setTab] = useState<InstallSourceTab>(props.initialTab ?? 'git');
  const [gitInput, setGitInput] = useState('');
  const [localPath, setLocalPath] = useState<string | null>(null);
  const [marketplaceFilter, setMarketplaceFilter] = useState<string>(props.initialMarketplace ?? ALL_MARKETPLACES);
  const [marketplaceQuery, setMarketplaceQuery] = useState('');

  const [planning, setPlanning] = useState(false);
  const [planError, setPlanError] = useState<string | null>(null);
  const [plan, setPlan] = useState<SkillPlanResponse | null>(null);
  const [selectedNames, setSelectedNames] = useState<Set<string>>(() => new Set());
  const [installing, setInstalling] = useState(false);
  const [installError, setInstallError] = useState<string | null>(null);

  const planIdRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const seqRef = useRef(0);

  const cancelActivePlan = useCallback((): void => {
    seqRef.current += 1;
    if (abortRef.current !== null) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    if (planIdRef.current !== null) {
      const id = planIdRef.current;
      planIdRef.current = null;
      void mutate('DELETE', `/skills/plan/${encodeURIComponent(id)}`).catch(() => {});
    }
  }, []);

  // Reset form and target each time the dialog opens.
  const prevOpen = useRef(false);
  useEffect(() => {
    if (open && !prevOpen.current) {
      cancelActivePlan();
      setScope(props.initialScope);
      setProject(props.initialProject ?? props.recentProjects[0] ?? null);
      setTab(props.initialTab ?? 'git');
      setGitInput('');
      setLocalPath(null);
      setMarketplaceFilter(props.initialMarketplace ?? ALL_MARKETPLACES);
      setMarketplaceQuery('');
      setPlanning(false);
      setPlanError(null);
      setPlan(null);
      setSelectedNames(new Set());
      setInstalling(false);
      setInstallError(null);
    } else if (!open && prevOpen.current) {
      cancelActivePlan();
    }
    prevOpen.current = open;
  }, [
    open,
    props.initialScope,
    props.initialProject,
    props.recentProjects,
    props.initialTab,
    props.initialMarketplace,
    cancelActivePlan,
  ]);

  // Always clean up any staged plan or in-flight clone on unmount.
  useEffect(() => cancelActivePlan, [cancelActivePlan]);

  const handleOpenChange = (next: boolean): void => {
    if (!next && installing) return;
    if (!next) {
      cancelActivePlan();
      setPlanning(false);
      setPlan(null);
    }
    onOpenChange(next);
  };

  const projectList = useMemo(() => {
    const out: string[] = [];
    if (project !== null && project !== '') out.push(project);
    for (const item of props.recentProjects) {
      if (!out.includes(item)) out.push(item);
    }
    return out;
  }, [project, props.recentProjects]);

  const projectOptions = useMemo(
    () => projectList.map((folder) => ({ value: folder, label: folderLabel(folder, home) })),
    [projectList, home],
  );

  const scopeOptions: Segment[] = [
    { value: 'user', label: SKILLS.scope.user },
    { value: 'project', label: SKILLS.scope.project },
  ];

  const targetReady = scope === 'user' || (project !== null && project.trim() !== '');

  const runPlan = async (source: PlanSource): Promise<void> => {
    if (!targetReady || planning) return;
    cancelActivePlan();
    const mySeq = seqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPlanning(true);
    setPlanError(null);
    setInstallError(null);

    try {
      const res = await mutate<SkillPlanResponse>(
        'POST',
        '/skills/plan',
        {
          source,
          target: scope === 'project' && project !== null ? { scope, project } : { scope: 'user' },
        },
        { timeoutMs: PLAN_TIMEOUT_MS, signal: controller.signal },
      );
      if (seqRef.current !== mySeq) {
        // User cancelled or closed the dialog while this response was in flight: clean up the staged folder.
        void mutate('DELETE', `/skills/plan/${encodeURIComponent(res.planId)}`).catch(() => {});
        return;
      }
      abortRef.current = null;
      planIdRef.current = res.planId;
      setPlan(res);
      setSelectedNames(new Set(res.skills.map((skill) => skill.name)));
      setPlanning(false);
    } catch (err: unknown) {
      if (seqRef.current !== mySeq) return;
      abortRef.current = null;
      setPlanning(false);
      if (err instanceof DashboardApiError && err.reason === SKILL_REFUSAL_REASONS.aborted) {
        return;
      }
      setPlanError(refusalMessage(err, SKILLS.install.errorTitle));
    }
  };

  const handleCancelPlanning = (): void => {
    cancelActivePlan();
    setPlanning(false);
  };

  const handleBack = (): void => {
    if (installing) return;
    cancelActivePlan();
    setPlan(null);
    setSelectedNames(new Set());
    setInstallError(null);
  };

  const handleChooseProject = async (): Promise<void> => {
    const picked = await pickFolder('work');
    if (picked !== null) {
      setProject(picked);
      props.onRememberProject?.(picked);
      setPlanError(null);
    }
  };

  const handleChooseLocalSkill = async (): Promise<void> => {
    const picked = await pickFolder('skill');
    if (picked !== null) {
      setLocalPath(picked);
      setPlanError(null);
    }
  };

  const handleGitSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    const trimmed = gitInput.trim();
    if (trimmed === '' || !targetReady || planning) return;
    void runPlan({ kind: 'git', input: trimmed });
  };

  const sources = props.marketplaces?.sources ?? [];
  const entries = props.marketplaces?.entries ?? [];
  const marketplaceSelectOptions = useMemo(
    () => [
      { value: ALL_MARKETPLACES, label: SKILLS.install.marketplaceAll },
      ...sources.map((src) => ({ value: src.name, label: src.name })),
    ],
    [sources],
  );
  const effectiveMarketplaceFilter =
    marketplaceFilter === ALL_MARKETPLACES || sources.some((src) => src.name === marketplaceFilter)
      ? marketplaceFilter
      : ALL_MARKETPLACES;

  const filteredEntries = useMemo(() => {
    const needle = marketplaceQuery.trim().toLowerCase();
    return entries.filter((entry) => {
      if (effectiveMarketplaceFilter !== ALL_MARKETPLACES && entry.marketplace !== effectiveMarketplaceFilter) {
        return false;
      }
      return matchesEntry(entry, needle);
    });
  }, [entries, effectiveMarketplaceFilter, marketplaceQuery]);

  const selectedSkills = useMemo(
    () => (plan === null ? [] : plan.skills.filter((skill) => selectedNames.has(skill.name))),
    [plan, selectedNames],
  );
  const hasConflict = selectedSkills.some((skill) => skill.conflict);
  const skippedHooks = useMemo(() => (plan === null ? [] : skippedHooksFromWarnings(plan.warnings)), [plan]);
  const skippedReserved = useMemo(() => (plan === null ? [] : skippedReservedFromWarnings(plan.warnings)), [plan]);
  const anyScripts = useMemo(() => (plan === null ? false : plan.skills.some((skill) => skill.hasScripts)), [plan]);

  const toggleSkill = (name: string): void => {
    setSelectedNames((current) => {
      const next = new Set(current);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const handleInstall = async (): Promise<void> => {
    if (plan === null || installing || selectedNames.size === 0) return;
    setInstalling(true);
    setInstallError(null);
    const selected = plan.skills.filter((skill) => selectedNames.has(skill.name));
    const conflictNames = selected.filter((skill) => skill.conflict).map((skill) => skill.name);
    const body: SkillInstallRequest = {
      planId: plan.planId,
      selectedNames: selected.map((skill) => skill.name),
      ...(conflictNames.length > 0 ? { overwriteNames: conflictNames } : {}),
    };
    try {
      const res = await mutate<SkillInstallResponse>('POST', '/skills/install', body, {
        timeoutMs: INSTALL_TIMEOUT_MS,
      });
      planIdRef.current = null;
      setInstalling(false);
      if (res.installed.length === 1) {
        toast.success(fill(SKILLS.install.installedToastOne, { name: res.installed[0] }));
      } else {
        toast.success(fill(SKILLS.install.installedToastMany, { n: res.installed.length }));
      }
      props.onInstalled(plan.scope, plan.scope === 'project' ? project : null);
      setPlan(null);
      onOpenChange(false);
    } catch (err: unknown) {
      setInstalling(false);
      if (err instanceof DashboardApiError && err.reason === SKILL_REFUSAL_REASONS.conflict) {
        setInstallError(SKILLS.install.postPreviewConflict);
      } else {
        setInstallError(refusalMessage(err, SKILLS.install.installErrorTitle));
      }
    }
  };

  const policyNotes: string[] = [];
  if (props.policy.lockedDown) policyNotes.push(SKILLS.policy.lockedDown);
  if (props.policy.requireSha) policyNotes.push(SKILLS.policy.requireSha);
  if (props.policy.allowlistCount > 0) policyNotes.push(SKILLS.policy.allowlist);

  const installLabel = hasConflict
    ? selectedNames.size === 1
      ? SKILLS.install.overwriteOne
      : fill(SKILLS.install.overwriteMany, { n: selectedNames.size })
    : selectedNames.size === 1
      ? SKILLS.install.installOne
      : fill(SKILLS.install.installMany, { n: selectedNames.size });

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent
        title={plan === null ? SKILLS.install.titleStep1 : SKILLS.install.titleStep2}
        description={
          plan === null
            ? SKILLS.install.descStep1
            : fill(SKILLS.install.descStep2, { target: tildePath(plan.targetDir, home) })
        }
        className={styles.dialog}
        onEscapeKeyDown={(event) => {
          if (installing) event.preventDefault();
        }}
        onInteractOutside={(event) => {
          if (installing) event.preventDefault();
        }}
      >
        {plan === null ? (
          <div className={styles.dialogBody}>
            <div className={styles.targetBox}>
              <div className={styles.targetRow}>
                <span className={styles.fieldLabel}>{SKILLS.install.targetLabel}</span>
                <SegmentedControl
                  label={SKILLS.install.targetLabel}
                  options={scopeOptions}
                  value={scope}
                  onValueChange={(next) => {
                    if (next === 'user' || next === 'project') {
                      if (planning) {
                        cancelActivePlan();
                        setPlanning(false);
                      }
                      setScope(next);
                      setPlanError(null);
                    }
                  }}
                />
              </div>
              {scope === 'project' ? (
                <div className={styles.projectPicker}>
                  {projectOptions.length > 0 ? (
                    <CompactField className={styles.projectSelect}>
                      <Select
                        label={SKILLS.scope.selectProjectLabel}
                        placeholder={SKILLS.scope.selectProjectPlaceholder}
                        options={projectOptions}
                        value={project ?? ''}
                        onValueChange={(value) => {
                          if (planning) {
                            cancelActivePlan();
                            setPlanning(false);
                          }
                          setProject(value);
                          setPlanError(null);
                        }}
                        menuWidth="content"
                      />
                    </CompactField>
                  ) : null}
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    disabled={planning}
                    onClick={() => {
                      void handleChooseProject();
                    }}
                  >
                    <FolderOpen size={14} strokeWidth={1.75} aria-hidden="true" />
                    {SKILLS.scope.chooseFolder}
                  </Button>
                </div>
              ) : null}
              {scope === 'project' && project === null ? (
                <p className={styles.policyNote}>{SKILLS.install.pickProjectFirst}</p>
              ) : null}
              {policyNotes.length > 0 ? <p className={styles.policyNote}>{policyNotes.join(' ')}</p> : null}
            </div>

            <Tabs
              value={tab}
              onValueChange={(next) => {
                if (next === 'git' || next === 'local' || next === 'marketplace') {
                  if (planning) {
                    cancelActivePlan();
                    setPlanning(false);
                  }
                  setTab(next);
                  setPlanError(null);
                }
              }}
            >
              <TabsList aria-label={SKILLS.install.tabsLabel}>
                <TabsTrigger value="git">{SKILLS.install.tabs.git}</TabsTrigger>
                <TabsTrigger value="local">{SKILLS.install.tabs.local}</TabsTrigger>
                <TabsTrigger value="marketplace">{SKILLS.install.tabs.marketplace}</TabsTrigger>
              </TabsList>

              <TabsContent value="git">
                <form className={styles.tabPanel} onSubmit={handleGitSubmit}>
                  {!props.gitAvailable ? (
                    <Alert tone="warning" title={SKILLS.install.gitMissingTitle}>
                      {SKILLS.install.gitMissingBody}
                    </Alert>
                  ) : null}
                  <Input
                    label={SKILLS.install.gitLabel}
                    placeholder={SKILLS.install.gitPlaceholder}
                    description={props.policy.requireSha ? SKILLS.install.gitHintRequireSha : SKILLS.install.gitHint}
                    value={gitInput}
                    disabled={planning}
                    onChange={(event) => {
                      setGitInput(event.target.value);
                      if (planError !== null) setPlanError(null);
                    }}
                  />
                  <div className={styles.dialogFooter}>
                    <div className={styles.footerEnd}>
                      <Button
                        type="submit"
                        variant="primary"
                        disabled={!targetReady || planning || !props.gitAvailable || gitInput.trim() === ''}
                      >
                        {SKILLS.install.inspectSource}
                      </Button>
                    </div>
                  </div>
                </form>
              </TabsContent>

              <TabsContent value="local">
                <div className={styles.tabPanel}>
                  <div className={styles.localBox}>
                    <p className={styles.drawerNote}>{SKILLS.install.localDescription}</p>
                    <div className={styles.inputActionRow}>
                      <Button
                        type="button"
                        variant="secondary"
                        disabled={planning}
                        onClick={() => {
                          void handleChooseLocalSkill();
                        }}
                      >
                        <FolderOpen size={14} strokeWidth={1.75} aria-hidden="true" />
                        {localPath === null ? SKILLS.install.localChoose : SKILLS.install.localChange}
                      </Button>
                    </div>
                    {localPath !== null ? (
                      <div className={styles.localPathRow}>
                        <PathText path={localPath} wrap />
                      </div>
                    ) : null}
                  </div>
                  <div className={styles.dialogFooter}>
                    <div className={styles.footerEnd}>
                      <Button
                        type="button"
                        variant="primary"
                        disabled={!targetReady || planning || localPath === null}
                        onClick={() => {
                          if (localPath !== null) void runPlan({ kind: 'local', path: localPath });
                        }}
                      >
                        {SKILLS.install.localInspect}
                      </Button>
                    </div>
                  </div>
                </div>
              </TabsContent>

              <TabsContent value="marketplace">
                <div className={styles.tabPanel}>
                  {sources.length === 0 ? (
                    <EmptyState
                      title={SKILLS.install.marketplaceEmptyTitle}
                      description={SKILLS.install.marketplaceEmptyBody}
                      action={
                        props.onOpenAddMarketplace === undefined ? undefined : (
                          <Button
                            type="button"
                            variant="secondary"
                            size="sm"
                            onClick={() => {
                              handleOpenChange(false);
                              props.onOpenAddMarketplace?.();
                            }}
                          >
                            {SKILLS.install.marketplaceAddAction}
                          </Button>
                        )
                      }
                    />
                  ) : (
                    <>
                      <div className={styles.catalogToolbar}>
                        {sources.length > 1 ? (
                          <CompactField className={styles.catalogFilter}>
                            <Select
                              label={SKILLS.install.marketplaceFilterLabel}
                              options={marketplaceSelectOptions}
                              value={effectiveMarketplaceFilter}
                              onValueChange={setMarketplaceFilter}
                              menuWidth="content"
                            />
                          </CompactField>
                        ) : null}
                        <CompactField className={styles.catalogSearch}>
                          <SearchField
                            label={SKILLS.install.marketplaceSearchLabel}
                            placeholder={SKILLS.install.marketplaceSearchPlaceholder}
                            value={marketplaceQuery}
                            onValueChange={setMarketplaceQuery}
                          />
                        </CompactField>
                      </div>

                      {filteredEntries.length === 0 ? (
                        <p className={styles.drawerNote}>
                          {fill(SKILLS.install.marketplaceNoMatches, { query: marketplaceQuery.trim() })}
                        </p>
                      ) : (
                        <ul className={styles.catalogList}>
                          {filteredEntries.map((entry) => {
                            const disabled = !targetReady || entry.noSkillsKnown || planning;
                            const countText =
                              entry.skillCount === null || entry.skillCount <= 0
                                ? null
                                : entry.skillCount === 1
                                  ? SKILLS.install.marketplaceSkillCountOne
                                  : fill(SKILLS.install.marketplaceSkillCountMany, { n: entry.skillCount });
                            return (
                              <li key={`${entry.marketplace}/${entry.name}`} className={styles.catalogRow}>
                                <div className={styles.catalogInfo}>
                                  <div className={styles.catalogTitleRow}>
                                    <span className={styles.catalogName}>{entry.name}</span>
                                    {effectiveMarketplaceFilter === ALL_MARKETPLACES ? (
                                      <Badge tone="neutral" size="sm">
                                        {entry.marketplace}
                                      </Badge>
                                    ) : null}
                                    {entry.noSkillsKnown ? (
                                      <Badge tone="neutral" size="sm">
                                        {SKILLS.install.marketplaceNoSkills}
                                      </Badge>
                                    ) : countText !== null ? (
                                      <Badge tone="neutral" size="sm">
                                        {countText}
                                      </Badge>
                                    ) : null}
                                    {!entry.noSkillsKnown && (entry.hasHooks || entry.hasMcp) ? (
                                      <Badge tone="warning" size="sm">
                                        {SKILLS.install.marketplaceSkipsHooks}
                                      </Badge>
                                    ) : null}
                                  </div>
                                  {entry.description !== '' ? (
                                    <p className={styles.catalogDesc} title={entry.description}>
                                      {entry.description}
                                    </p>
                                  ) : null}
                                </div>
                                <Button
                                  type="button"
                                  variant="secondary"
                                  size="sm"
                                  disabled={disabled}
                                  onClick={() => {
                                    void runPlan({
                                      kind: 'marketplace',
                                      marketplace: entry.marketplace,
                                      plugin: entry.name,
                                    });
                                  }}
                                >
                                  {SKILLS.install.marketplaceInspect}
                                </Button>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </>
                  )}
                </div>
              </TabsContent>
            </Tabs>

            {planning ? (
              <div className={styles.planningBar} role="status">
                <span className={styles.planningStatus}>
                  <MorphLoader status="loading" size={16} />
                  <LiveLabel active>{SKILLS.install.checkingLabel}</LiveLabel>
                </span>
                <Button type="button" variant="ghost" size="sm" onClick={handleCancelPlanning}>
                  {SKILLS.install.cancelCheck}
                </Button>
              </div>
            ) : null}

            {planError !== null ? (
              <Alert tone="danger" title={SKILLS.install.errorTitle}>
                {planError}
              </Alert>
            ) : null}
          </div>
        ) : (
          <div className={styles.dialogBody}>
            <PlanSummary plan={plan} />

            {skippedHooks.length > 0 ? (
              <Alert tone="warning" title={SKILLS.install.skippedHooksTitle}>
                {fill(SKILLS.install.skippedHooksBody, { items: skippedHooks.join(', ') })}
              </Alert>
            ) : null}

            {skippedReserved.length > 0 ? (
              <Alert tone="warning" title={SKILLS.install.skippedReservedTitle}>
                {fill(SKILLS.install.skippedReservedBody, { items: skippedReserved.join(', ') })}
              </Alert>
            ) : null}

            {anyScripts ? <p className={styles.drawerNote}>{SKILLS.install.scriptsPreviewNote}</p> : null}

            {plan.skills.length > 1 ? (
              <>
                <div className={styles.selectBar}>
                  <span className={styles.metaText}>
                    {fill(SKILLS.install.selectedCount, {
                      selected: selectedNames.size,
                      total: plan.skills.length,
                    })}
                  </span>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    disabled={installing}
                    onClick={() => {
                      if (selectedNames.size === plan.skills.length) {
                        setSelectedNames(new Set());
                      } else {
                        setSelectedNames(new Set(plan.skills.map((skill) => skill.name)));
                      }
                    }}
                  >
                    {selectedNames.size === plan.skills.length
                      ? SKILLS.install.clearSelection
                      : SKILLS.install.selectAll}
                  </Button>
                </div>
                <div className={styles.previewList}>
                  {plan.skills.map((skill) => (
                    <PlannedSkillCard
                      key={skill.name}
                      skill={skill}
                      checked={selectedNames.has(skill.name)}
                      disabled={installing}
                      onToggle={() => toggleSkill(skill.name)}
                    />
                  ))}
                </div>
              </>
            ) : (
              plan.skills.map((skill) => (
                <div key={skill.name} className={styles.previewCard}>
                  <div className={styles.previewInfo}>
                    <div className={styles.skillHeader}>
                      <span className={styles.skillName}>/{skill.name}</span>
                      <span className={styles.metaText}>{formatBytes(skill.totalBytes)}</span>
                      {skill.conflict ? (
                        <Badge tone="warning" size="sm">
                          {SKILLS.install.willOverwrite}
                        </Badge>
                      ) : null}
                      {skill.hasScripts ? (
                        <Badge tone="warning" size="sm">
                          {SKILLS.install.includesScripts}
                        </Badge>
                      ) : null}
                    </div>
                    {skill.description !== '' ? <p className={styles.previewDesc}>{skill.description}</p> : null}
                  </div>
                  <PlannedSkillFiles skill={skill} />
                </div>
              ))
            )}

            {hasConflict ? (
              <Alert tone="warning" title={SKILLS.install.overwriteTitle}>
                {SKILLS.install.overwriteNotice}
              </Alert>
            ) : null}

            {installError !== null ? (
              <Alert tone="danger" title={SKILLS.install.installErrorTitle}>
                {installError}
              </Alert>
            ) : null}

            <div className={styles.dialogFooter}>
              <Button type="button" variant="ghost" disabled={installing} onClick={handleBack}>
                {SKILLS.install.back}
              </Button>
              <div className={styles.footerEnd}>
                <Button
                  type="button"
                  variant="primary"
                  loading={installing}
                  disabled={selectedNames.size === 0}
                  onClick={() => {
                    void handleInstall();
                  }}
                >
                  {installLabel}
                </Button>
              </div>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
