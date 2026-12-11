import { useLayoutEffect, useRef, useState, type ReactElement } from 'react';

import { CodePanel } from '../../components/arc-x/code-panel/code-panel';
import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Rule } from '../../components/arc-x/rule/rule';
import { Alert } from '../../components/arc/alert/alert';
import { Badge, type BadgeColor, type BadgeTone } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { Drawer, DrawerContent, useDrawerItem } from '../../components/arc/drawer/drawer';
import { DashboardApiError, mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration } from '../../lib/connection';
import { formatBytes, formatRelativeTime } from '../../lib/format';
import { refusalMessage, shortSha, SKILLS, skippedHooksFromWarnings } from '../../lib/skills-strings';
import {
  SKILL_REFUSAL_REASONS,
  type RemoveSkillRequest,
  type RemoveSkillResponse,
  type SkillDetailResponse,
  type SkillListItem,
  type SkillOrigin,
  type SkillProvenance,
  type SkillScope,
  type SkillUpdateCandidate,
  type UpdateSkillRequest,
  type UpdateSkillResponse,
} from '../../lib/skills-types';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import styles from './skills.module.css';

const UPDATE_TIMEOUT_MS = 120_000;

export function originBadgeProps(origin: SkillOrigin): { color?: BadgeColor; tone?: BadgeTone } {
  switch (origin) {
    case 'github':
      return { color: 'sky' };
    case 'git':
      return { color: 'teal' };
    case 'marketplace':
      return { color: 'violet' };
    case 'local':
      return { color: 'amber' };
    case 'claude':
      return { color: 'orchid' };
    default:
      return { tone: 'neutral' };
  }
}

export interface SkillDrawerProps {
  skill: SkillListItem | null;
  dirName?: string;
  scope: SkillScope;
  project?: string;
  updateCandidate?: SkillUpdateCandidate;
  onClose: () => void;
  onUpdated: (name: string) => void;
  onRemoved: (name: string) => void;
}

function provenanceRows(prov: SkillProvenance, modifiedLocally: boolean, hasUpdate: boolean): KeyValueItem[] {
  const items: KeyValueItem[] = [];
  const src = prov.source;
  if (src.kind === 'git') {
    items.push({
      key: 'from',
      label: SKILLS.drawer.sourceLabel,
      value: src.raw || src.url,
      mono: true,
      copy: src.url,
    });
    if (src.subdir !== undefined && src.subdir !== '') {
      items.push({ key: 'subdir', label: SKILLS.drawer.subdirLabel, value: src.subdir, mono: true });
    }
    if (src.sha !== '') {
      items.push({
        key: 'commit',
        label: SKILLS.drawer.commitLabel,
        value: shortSha(src.sha),
        mono: true,
        copy: src.sha,
      });
    }
  } else if (src.kind === 'marketplace') {
    items.push({ key: 'marketplace', label: SKILLS.drawer.marketplaceLabel, value: src.marketplace });
    items.push({ key: 'plugin', label: SKILLS.drawer.pluginLabel, value: src.plugin, mono: true });
    if (src.sourceUrl !== undefined && src.sourceUrl !== '') {
      items.push({
        key: 'from',
        label: SKILLS.drawer.sourceLabel,
        value: src.sourceUrl,
        mono: true,
        copy: src.sourceUrl,
      });
    }
    if (src.subdir !== undefined && src.subdir !== '') {
      items.push({ key: 'subdir', label: SKILLS.drawer.subdirLabel, value: src.subdir, mono: true });
    }
    if (src.sha !== undefined && src.sha !== '') {
      items.push({
        key: 'commit',
        label: SKILLS.drawer.commitLabel,
        value: shortSha(src.sha),
        mono: true,
        copy: src.sha,
      });
    }
  } else {
    items.push({
      key: 'from',
      label: SKILLS.drawer.sourceLabel,
      value: <PathText path={src.path} maxChars={44} />,
      mono: true,
      copy: src.path,
    });
  }

  items.push({
    key: 'installed',
    label: SKILLS.drawer.installedLabel,
    value: formatRelativeTime(prov.installedAt),
  });
  if (prov.updatedAt !== prov.installedAt) {
    items.push({
      key: 'updated',
      label: SKILLS.drawer.updatedLabel,
      value: formatRelativeTime(prov.updatedAt),
    });
  }
  const statusText = hasUpdate
    ? SKILLS.status.updateAvailable
    : modifiedLocally
      ? SKILLS.status.modifiedLocally
      : SKILLS.status.upToDate;
  items.push({
    key: 'status',
    label: SKILLS.drawer.statusLabel,
    value: statusText,
  });
  return items;
}

function SkillDrawerBody(
  props: SkillDrawerProps & {
    skill: SkillListItem;
    markRemoved: () => void;
  },
): ReactElement {
  const { skill, scope, project, updateCandidate } = props;
  const effectiveDirName = props.dirName ?? skill.dirName;
  const params = new URLSearchParams({ scope, name: skill.name });
  if (scope === 'project' && project !== undefined) params.set('project', project);
  if (effectiveDirName !== undefined && effectiveDirName !== '') {
    params.set('dirName', effectiveDirName);
  } else if (skill.path !== '') {
    params.set('path', skill.path);
  }
  const detailPath = `/skills/detail?${params.toString()}`;
  const detail = useJson<SkillDetailResponse>(detailPath);

  const [updating, setUpdating] = useState(false);
  const [needsForce, setNeedsForce] = useState(false);
  const [forceOpen, setForceOpen] = useState(false);
  const [updateWarnings, setUpdateWarnings] = useState<string[]>([]);
  const pendingForceResult = useRef<UpdateSkillResponse | null>(null);
  const mountedConnection = useRef(getConnectionGeneration()).current;

  const assertSameConnection = (): void => {
    if (getConnectionGeneration() !== mountedConnection) {
      throw new DashboardApiError(409, 'E_CONFLICT', 'Connection changed.', SKILL_REFUSAL_REASONS.aborted);
    }
  };

  const shownSkill = detail.data?.skill ?? skill;
  const provenance = detail.data?.provenance ?? skill.provenance ?? null;
  const files = detail.data?.files;
  const hasScripts = files?.some((file) => file.isScript) === true;
  const hasUpdate = updateCandidate?.hasUpdate === true;
  const requireForceConfirm = shownSkill.modifiedLocally || needsForce;

  const targetDirName = shownSkill.dirName ?? effectiveDirName;
  const updateKey = shownSkill.managed ? (targetDirName ?? shownSkill.name) : shownSkill.name;

  const updateBody = (force: boolean): UpdateSkillRequest => ({
    scope,
    ...(scope === 'project' && project !== undefined ? { project } : {}),
    name: updateKey,
    ...(targetDirName === undefined ? {} : { dirName: targetDirName }),
    ...(force ? { force: true } : {}),
  });

  const handleUpdateResult = (res: UpdateSkillResponse): void => {
    const skipped = skippedHooksFromWarnings(res.warnings);
    setUpdateWarnings(skipped);
    setNeedsForce(false);
    if (skipped.length > 0) {
      toast.warning(fill(SKILLS.list.updatedSkippedToast, { name: updateKey }));
    } else {
      toast.success(fill(SKILLS.list.updatedToast, { name: updateKey }));
    }
    detail.reload();
    props.onUpdated(updateKey);
  };

  const handleDirectUpdate = async (): Promise<void> => {
    if (updating || getConnectionGeneration() !== mountedConnection) return;
    setUpdating(true);
    try {
      const res = await mutate<UpdateSkillResponse>('POST', '/skills/update', updateBody(false), {
        timeoutMs: UPDATE_TIMEOUT_MS,
      });
      if (getConnectionGeneration() !== mountedConnection) return;
      handleUpdateResult(res);
    } catch (err: unknown) {
      if (getConnectionGeneration() !== mountedConnection) return;
      if (err instanceof DashboardApiError && err.reason === SKILL_REFUSAL_REASONS.localEdits) {
        setNeedsForce(true);
        setForceOpen(true);
      } else {
        toast.error(refusalMessage(err, fill(SKILLS.list.updateFailed, { name: updateKey })));
      }
    } finally {
      setUpdating(false);
    }
  };

  const handleForceUpdate = async (): Promise<void> => {
    assertSameConnection();
    const res = await mutate<UpdateSkillResponse>('POST', '/skills/update', updateBody(true), {
      timeoutMs: UPDATE_TIMEOUT_MS,
    });
    assertSameConnection();
    pendingForceResult.current = res;
  };

  const handleForceUpdateDone = (): void => {
    const res = pendingForceResult.current;
    pendingForceResult.current = null;
    if (res !== null && getConnectionGeneration() === mountedConnection) handleUpdateResult(res);
  };

  const handleRemoveConfirm = async (): Promise<void> => {
    assertSameConnection();
    const body: RemoveSkillRequest = {
      scope,
      ...(scope === 'project' && project !== undefined ? { project } : {}),
      name: shownSkill.name,
      ...(targetDirName === undefined ? {} : { dirName: targetDirName }),
    };
    await mutate<RemoveSkillResponse>('DELETE', '/skills', body);
  };

  const handleRemoveDone = (): void => {
    props.markRemoved();
    toast.success(fill(SKILLS.list.removedToast, { name: shownSkill.name }));
    props.onRemoved(shownSkill.name);
    props.onClose();
  };

  const skippedRecorded = provenance?.skippedHooksOrMcp ?? [];

  return (
    <div className={styles.drawerBody}>
      <div className={styles.badgeRow}>
        <Badge tone="neutral" size="sm">
          {shownSkill.scope === 'project' ? SKILLS.drawer.scopeProject : SKILLS.drawer.scopeUser}
        </Badge>
        <Badge size="sm" {...originBadgeProps(shownSkill.origin)}>
          {SKILLS.origin[shownSkill.origin]}
        </Badge>
        {hasUpdate ? (
          <Badge tone="warning" size="sm">
            {SKILLS.status.update}
          </Badge>
        ) : null}
        {shownSkill.modifiedLocally ? (
          <Badge tone="warning" size="sm">
            {SKILLS.status.modified}
          </Badge>
        ) : null}
        {shownSkill.shadowedBy !== undefined ? (
          <Badge tone="info" size="sm">
            {SKILLS.status.shadowed}
          </Badge>
        ) : null}
        {shownSkill.disabled ? (
          <Badge tone="neutral" size="sm">
            {SKILLS.status.disabled}
          </Badge>
        ) : null}
      </div>

      {shownSkill.shadowedBy !== undefined ? (
        <Alert tone="info" title={fill(SKILLS.drawer.shadowedNote, { by: shownSkill.shadowedBy })} />
      ) : null}

      {updateWarnings.length > 0 ? (
        <Alert tone="warning" title={SKILLS.drawer.updateWarningTitle}>
          {fill(SKILLS.drawer.skippedHooksBody, { items: updateWarnings.join(', ') })}
        </Alert>
      ) : null}

      <section className={styles.drawerSection} aria-label={SKILLS.drawer.locationTitle}>
        <h3 className={styles.drawerHeading}>{SKILLS.drawer.locationTitle}</h3>
        <KeyValue
          layout="rows"
          ariaLabel={SKILLS.drawer.locationTitle}
          items={[
            {
              key: 'path',
              label: SKILLS.drawer.pathLabel,
              value: <PathText path={shownSkill.path} maxChars={44} />,
              mono: true,
              copy: shownSkill.path,
            },
          ]}
        />
      </section>

      {provenance !== null ? (
        <>
          <Rule />
          <section className={styles.drawerSection} aria-label={SKILLS.drawer.provenanceTitle}>
            <h3 className={styles.drawerHeading}>{SKILLS.drawer.provenanceTitle}</h3>
            <KeyValue
              layout="rows"
              ariaLabel={SKILLS.drawer.provenanceTitle}
              items={provenanceRows(provenance, shownSkill.modifiedLocally, hasUpdate)}
            />
            {skippedRecorded.length > 0 ? (
              <Alert tone="warning" title={SKILLS.drawer.skippedHooksTitle}>
                {fill(SKILLS.drawer.skippedHooksBody, { items: skippedRecorded.join(', ') })}
              </Alert>
            ) : null}
          </section>
        </>
      ) : null}

      <Rule />
      <section className={styles.drawerSection} aria-label={SKILLS.drawer.filesTitle}>
        <h3 className={styles.drawerHeading}>{SKILLS.drawer.filesTitle}</h3>
        {detail.error !== undefined && detail.data === undefined ? (
          <Alert tone="danger" title={SKILLS.drawer.loadErrorTitle}>
            <span className={styles.errorBody}>
              <span>{refusalMessage(detail.error, SKILLS.drawer.loadErrorTitle)}</span>
              <Button type="button" variant="secondary" size="sm" onClick={detail.reload}>
                {SKILLS.list.tryAgain}
              </Button>
            </span>
          </Alert>
        ) : files === undefined ? (
          <div className={styles.drawerSection}>
            <Placeholder height={32} radius="control" />
            <Placeholder height={32} radius="control" />
          </div>
        ) : (
          <>
            <ul className={styles.fileList}>
              {files.map((file) => (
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
            {hasScripts ? <p className={styles.drawerNote}>{SKILLS.drawer.scriptsNote}</p> : null}
          </>
        )}
      </section>

      <Rule />
      <section className={styles.drawerSection} aria-label={SKILLS.drawer.markdownTitle}>
        <h3 className={styles.drawerHeading}>{SKILLS.drawer.markdownTitle}</h3>
        {detail.data === undefined && detail.error === undefined ? (
          <Placeholder height={140} radius="panel" />
        ) : detail.data !== undefined ? (
          <>
            <CodePanel code={detail.data.markdown} label="SKILL.md" wrap maxLines={28} />
            {detail.data.truncated ? <p className={styles.drawerNote}>{SKILLS.drawer.truncatedNote}</p> : null}
          </>
        ) : null}
      </section>

      {!shownSkill.canRemove ? (
        <>
          <Rule />
          <p className={styles.drawerNote}>
            {shownSkill.origin === 'claude' ? SKILLS.drawer.claudeNote : SKILLS.drawer.readOnlyNote}
          </p>
        </>
      ) : null}

      {shownSkill.managed || shownSkill.canRemove ? (
        <>
          <Rule />
          <div className={styles.drawerFooter}>
            {shownSkill.managed ? (
              requireForceConfirm ? (
                <ConfirmPopover
                  tone="neutral"
                  align="end"
                  open={forceOpen}
                  onOpenChange={setForceOpen}
                  trigger={{ kind: 'button', label: SKILLS.list.updateButton, variant: 'secondary', size: 'sm' }}
                  title={fill(SKILLS.confirmUpdate.title, { name: updateKey })}
                  description={SKILLS.confirmUpdate.description}
                  confirmLabel={SKILLS.confirmUpdate.confirmLabel}
                  workingLabel={SKILLS.confirmUpdate.workingLabel}
                  successLabel={SKILLS.confirmUpdate.successLabel}
                  errorTitle={SKILLS.confirmUpdate.errorTitle}
                  onConfirm={handleForceUpdate}
                  onDone={handleForceUpdateDone}
                />
              ) : (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  loading={updating}
                  onClick={() => {
                    void handleDirectUpdate();
                  }}
                >
                  {SKILLS.list.updateButton}
                </Button>
              )
            ) : null}
            {shownSkill.canRemove ? (
              <ConfirmPopover
                tone="danger"
                align="end"
                trigger={{ kind: 'button', label: SKILLS.list.removeButton, variant: 'danger', size: 'sm' }}
                title={fill(SKILLS.confirmRemove.title, { name: shownSkill.name })}
                description={
                  <>
                    <span>{SKILLS.confirmRemove.description}</span>
                    <span className={styles.confirmPath}>
                      <PathText path={shownSkill.path} wrap />
                    </span>
                  </>
                }
                notice={shownSkill.origin === 'manual' ? SKILLS.confirmRemove.manualNotice : undefined}
                confirmLabel={SKILLS.confirmRemove.confirmLabel}
                workingLabel={SKILLS.confirmRemove.workingLabel}
                successLabel={SKILLS.confirmRemove.successLabel}
                errorTitle={SKILLS.confirmRemove.errorTitle}
                onConfirm={handleRemoveConfirm}
                onDone={handleRemoveDone}
              />
            ) : null}
          </div>
        </>
      ) : null}
    </div>
  );
}

/** Right-hand detail drawer for one skill: location, provenance, files, SKILL.md preview, and update/remove actions. */
export function SkillDrawer(props: SkillDrawerProps): ReactElement {
  const shown = useDrawerItem(props.skill) ?? null;
  const open = props.skill !== null;
  const opener = useRef<HTMLElement | null>(null);
  const removedRef = useRef(false);

  useLayoutEffect(() => {
    if (!open) return;
    removedRef.current = false;
    const active = document.activeElement;
    opener.current = active instanceof HTMLElement && active !== document.body ? active : null;
  }, [open]);

  return (
    <Drawer
      open={open}
      onOpenChange={(next) => {
        if (!next) props.onClose();
      }}
    >
      <DrawerContent
        side="right"
        title={shown === null ? SKILLS.drawer.fallbackTitle : `/${shown.name}`}
        description={shown === null ? undefined : shown.description || SKILLS.list.noDescription}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          if (removedRef.current) {
            removedRef.current = false;
            document.querySelector<HTMLElement>('[data-scroll-root]')?.focus({ preventScroll: true });
            return;
          }
          if (opener.current !== null && opener.current.isConnected) {
            opener.current.focus({ preventScroll: true });
          } else {
            document.querySelector<HTMLElement>('[data-scroll-root]')?.focus({ preventScroll: true });
          }
        }}
      >
        {shown === null ? null : (
          <SkillDrawerBody
            key={`${shown.scope}:${props.project ?? ''}:${shown.path}`}
            {...props}
            skill={shown}
            markRemoved={() => {
              removedRef.current = true;
            }}
          />
        )}
      </DrawerContent>
    </Drawer>
  );
}
