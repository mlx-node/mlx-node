import { AnimatePresence, motion, type Transition } from 'motion/react';
import {
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import { useSearchParams } from 'react-router-dom';

import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Button } from '../../components/arc/button/button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { motionTokens } from '../../components/arc/motion-tokens';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Switch } from '../../components/arc/switch/switch';
import { DashboardApiError, mutate } from '../../lib/api';
import { CHAT, fill } from '../../lib/chat-strings';
import type { ConversationRow, PermissionMode } from '../../lib/chat-types';
import { getConnectionGeneration, subscribeConnection } from '../../lib/connection';
import { modeRank } from '../../lib/permission-text';
import { SETTINGS } from '../../lib/settings-strings';
import type { MarketplacesResponse, SkillPolicyInfo, SkillScope } from '../../lib/skills-types';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import { recentFolders } from '../chat/drafts';
import { useChatHost } from '../chat/use-chat-host';
import { CARD_ARM_MS } from '../chat/work/permission';
import { ICONS, modeNote } from '../chat/work/permission-mode';
import modeStyles from '../chat/work/permission-mode.module.css';
import { AnswersSection } from './answers-section';
import { InstallSkillDialog, type InstallSourceTab } from './install-skill-dialog';
import { MarketplacesSection } from './marketplaces-section';
import styles from './settings.module.css';
import { SkillsSection } from './skills-section';

const WORK = SETTINGS.work;

interface WorkSettings {
  claudeCode: boolean;
  defaultPermissionMode: PermissionMode;
}

type Raised = 'auto' | 'bypass';

const PUT_PATH = '/chat/work/settings';
const MODES: readonly PermissionMode[] = ['ask', 'auto', 'bypass'];
const TONES: Record<PermissionMode, 'neutral' | 'active' | 'danger'> = {
  ask: 'neutral',
  auto: 'active',
  bypass: 'danger',
};

/** What a raised default allows: the sentences of the conversation's confirm for that mode, with no folder name. */
function defaultConfirmLines(target: Raised, temp: string | null): ReactNode[] {
  const p = CHAT.permission;
  const folder = p.theFolder;
  const c = WORK.defaultConfirm;
  const lines: ReactNode[] = [fill(c.lead, { mode: p.modes[target] })];
  if (target === 'auto') {
    const a = p.auto;
    const place = temp === null ? folder : fill(p.orTemp, { folder, temp });
    lines.push(fill(a.line1, { place }));
    if (temp !== null) lines.push(fill(a.temp, { temp }));
    lines.push(fill(a.line2, { place }), fill(a.line3, { folder }));
    lines.push(
      <>
        {`${a.line4Start} `}
        <code className={modeStyles.code}>{a.line4Code}</code>
        {` ${a.line4End}`}
      </>,
    );
  } else {
    const b = p.bypass;
    lines.push(fill(b.line1, { folder }), b.line2, b.line3, b.line4);
  }
  lines.push(c.after);
  return lines;
}

/**
 * The confirm of a raised default, in the look of a conversation's mode confirm and as strong: its action counts a
 * press only when it is a trusted event of the user and the text it confirms has been on screen for
 * {@link CARD_ARM_MS}; any change of that text starts the clock again. Mount it with `key={target}` so each target
 * has a clock of its own.
 */
function DefaultConfirmView(props: {
  target: Raised;
  temp: string | null;
  /** The host state (its temp root) has come: until then the text is not shown and the action does not arm. */
  ready: boolean;
  pending: boolean;
  onBack: () => void;
  onConfirm: () => void;
}): ReactElement {
  const textRef = useRef<HTMLDivElement | null>(null);
  const shownAt = useRef<number | null>(null);
  useLayoutEffect(() => {
    shownAt.current = props.ready ? performance.now() : null;
  }, [props.target, props.temp, props.ready]);
  const press = (event: MouseEvent<HTMLButtonElement>): void => {
    if (event.nativeEvent.isTrusted !== true) return;
    if (shownAt.current === null || event.timeStamp - shownAt.current < CARD_ARM_MS) return;
    props.onConfirm();
  };
  const mode = CHAT.permission.modes[props.target];
  return (
    <div className={modeStyles.confirm} data-default-confirm={props.target}>
      <div ref={textRef} tabIndex={-1} className={modeStyles.text}>
        {props.ready ? (
          defaultConfirmLines(props.target, props.temp).map((line, index) => (
            <p key={index} className={modeStyles.line}>
              {line}
            </p>
          ))
        ) : (
          <p className={modeStyles.line}>
            <Placeholder width="90%" inline />
          </p>
        )}
      </div>
      <div className={modeStyles.actions}>
        <Button type="button" variant="ghost" size="sm" disabled={props.pending} onClick={props.onBack}>
          {CHAT.permission.back}
        </Button>
        <Button
          type="button"
          variant={props.target === 'bypass' ? 'danger' : 'primary'}
          size="sm"
          loading={props.pending}
          onClick={press}
        >
          {fill(WORK.defaultConfirm.confirm, { mode })}
        </Button>
      </div>
    </div>
  );
}

/** The full note of the picked mode under the row: its shield in the mode's tone, the height and the text move. */
function DefaultModePanel(props: { mode: PermissionMode; temp: string | null }): ReactElement {
  const still = useStaticMotion();
  const inner = useRef<HTMLDivElement | null>(null);
  const [height, setHeight] = useState<number | null>(null);
  useLayoutEffect(() => {
    const node = inner.current;
    if (node === null) return;
    const measure = (): void => setHeight(node.offsetHeight);
    measure();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
    observer?.observe(node);
    return () => observer?.disconnect();
  }, []);
  const swap: Transition = still
    ? { duration: 0 }
    : { duration: motionX.swap.in.duration, ease: [...motionX.swap.in.ease] };
  return (
    <motion.div
      className={styles.modePanel}
      data-tone={TONES[props.mode]}
      initial={false}
      animate={height === null ? undefined : { height }}
      transition={still ? { duration: 0 } : motionTokens.spring.smooth}
    >
      <div ref={inner} className={styles.modePanelInner}>
        <AnimatePresence mode="popLayout" initial={false}>
          <motion.div
            key={props.mode}
            className={styles.modePanelLine}
            initial={{ opacity: 0, y: still ? 0 : motionX.reveal.rise }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, transition: still ? { duration: 0 } : { duration: motionX.swap.out.duration } }}
            transition={swap}
          >
            <span className={styles.modePanelIcon} aria-hidden="true">
              {ICONS[props.mode]}
            </span>
            <p className={styles.modePanelText}>{modeNote(props.mode, null, props.temp)}</p>
          </motion.div>
        </AnimatePresence>
      </div>
    </motion.div>
  );
}

function WorkSection(props: { onClaudeCodeChange?: () => void }): ReactElement {
  const titleId = useId();
  const noteId = useId();
  const defaultTitleId = useId();
  const defaultNoteId = useId();
  const work = useJson<WorkSettings>(PUT_PATH);
  const host = useChatHost().state;
  const [saved, setSaved] = useState<WorkSettings | null>(null);
  const [asked, setAsked] = useState<Raised | null>(null);
  const [lastAsked, setLastAsked] = useState<Raised>('auto');
  if (asked !== null && asked !== lastAsked) setLastAsked(asked);
  const [raising, setRaising] = useState(false);
  // A move down, or a raise the Control Panel accepted, shown until the stream says anything other than `base` (the
  // mode it said when the save started): a newer value from another window replaces it as well as the echo does.
  const [optimistic, setOptimistic] = useState<{ mode: PermissionMode; base: PermissionMode | null } | null>(null);
  const shown = saved ?? work.data ?? null;
  // The host's stream says the default as it is now, a change from another window included.
  const current: PermissionMode | null = host?.permissionDefault ?? shown?.defaultPermissionMode ?? null;
  const selected = optimistic?.mode ?? current;
  const temp = host?.tempRoot ?? null;
  useEffect(() => {
    if (optimistic !== null && (current === optimistic.mode || current !== optimistic.base)) setOptimistic(null);
  }, [optimistic, current]);

  // One save at a time: a pick made while one runs waits for it, then is decided against the mode shown then.
  const busy = useRef(false);
  const unsaved = useRef(false);
  const queued = useRef<PermissionMode | null>(null);
  const pickRef = useRef<(target: PermissionMode) => void>(() => {});
  const settle = (): void => {
    busy.current = false;
    const next = queued.current;
    queued.current = null;
    if (next !== null) pickRef.current(next);
  };

  const saveClaudeCode = (claudeCode: boolean): void => {
    const before = shown;
    if (shown !== null) setSaved({ ...shown, claudeCode });
    mutate<WorkSettings>('PUT', PUT_PATH, { claudeCode }).then(
      (next) => {
        setSaved(next);
        props.onClaudeCodeChange?.();
      },
      () => {
        setSaved(before);
        toast.error(WORK.saveFailed);
      },
    );
  };

  const pick = (target: PermissionMode): void => {
    if (selected === null) return;
    // While a save runs the latest pick replaces the queued one, the shown value included.
    if (busy.current) {
      queued.current = target;
      return;
    }
    // The shown value is picked again only to retry a save that failed.
    if (target === selected && !unsaved.current) return;
    if (modeRank(target) > modeRank(selected)) {
      if (target !== 'ask') setAsked(target);
      return;
    }
    busy.current = true;
    setOptimistic({ mode: target, base: current });
    mutate<WorkSettings>('PUT', PUT_PATH, { defaultPermissionMode: target }).then(
      (next) => {
        unsaved.current = false;
        setSaved(next);
        settle();
      },
      () => {
        // The Control Panel keeps a move down in memory even when its file write fails: the same pick writes it again.
        unsaved.current = true;
        setOptimistic(null);
        toast.error(WORK.defaultSaveFailed);
        work.reload();
        settle();
      },
    );
  };
  useLayoutEffect(() => {
    pickRef.current = pick;
  });

  const closeConfirm = (): void => {
    if (raising) return;
    setAsked(null);
  };

  const raise = (target: Raised): void => {
    if (raising || busy.current || host === null) return;
    busy.current = true;
    setRaising(true);
    const base = current;
    const named = target === 'auto' && temp !== null ? { temp } : {};
    mutate<WorkSettings>('PUT', PUT_PATH, { defaultPermissionMode: target, up: true, ...named }).then(
      (next) => {
        unsaved.current = false;
        setSaved(next);
        setOptimistic({ mode: next.defaultPermissionMode, base });
        setRaising(false);
        setAsked(null);
        settle();
      },
      (err: unknown) => {
        work.reload();
        setRaising(false);
        if (err instanceof DashboardApiError && (err.reason === 'mode-changed' || err.reason === 'temp-unnamed')) {
          setAsked(null);
        } else {
          unsaved.current = true;
          toast.error(WORK.defaultConfirm.failed);
        }
        settle();
      },
    );
  };

  // A confirm the default reached meanwhile (another window) is stale: it closes.
  const reached = asked !== null && current !== null && modeRank(current) >= modeRank(asked);
  useEffect(() => {
    if (reached && !raising) setAsked(null);
  }, [reached, raising]);

  const options: Segment[] = MODES.map((mode) => ({
    value: mode,
    label: CHAT.permission.modes[mode],
    accessory: (
      <span className={styles.segmentIcon} aria-hidden="true">
        {ICONS[mode]}
      </span>
    ),
  }));

  return (
    <PageSection title={WORK.title}>
      <div className={styles.group}>
        {shown === null && work.error !== undefined ? (
          <p className={styles.status}>{WORK.unavailable}</p>
        ) : (
          <>
            <div className={styles.toggleRow}>
              <div className={styles.toggleText}>
                <span id={titleId} className={styles.toggleTitle}>
                  {WORK.claudeCode}
                </span>
                <p id={noteId} className={styles.groupDescription}>
                  {shown === null ? <Placeholder width="70%" inline /> : shown.claudeCode ? WORK.on : WORK.off}
                </p>
              </div>
              <Switch
                aria-labelledby={titleId}
                aria-describedby={noteId}
                checked={shown?.claudeCode ?? false}
                disabled={shown === null}
                onCheckedChange={saveClaudeCode}
              />
            </div>
            <div className={styles.modeRow}>
              <div className={styles.modeHead}>
                <div className={styles.toggleText}>
                  <span id={defaultTitleId} className={styles.toggleTitle}>
                    {WORK.defaultMode}
                  </span>
                  <p id={defaultNoteId} className={styles.groupDescription}>
                    {WORK.defaultModeNote}
                  </p>
                </div>
                {selected === null ? (
                  <Placeholder width={200} height={32} />
                ) : (
                  <div className={styles.modeControl} data-tone={TONES[selected]}>
                    <SegmentedControl
                      label={WORK.defaultMode}
                      options={options}
                      value={selected}
                      onValueChange={(value) => {
                        const target = MODES.find((mode) => mode === value);
                        if (target !== undefined) pick(target);
                      }}
                    />
                  </div>
                )}
              </div>
              {selected === null ? null : <DefaultModePanel mode={selected} temp={temp} />}
            </div>
          </>
        )}
      </div>
      <Dialog
        open={asked !== null}
        onOpenChange={(open) => {
          if (!open) closeConfirm();
        }}
      >
        <DialogContent
          title={fill(WORK.defaultConfirm.title, { mode: CHAT.permission.modes[lastAsked] })}
          aria-describedby={undefined}
          className={modeStyles.dialog}
          onEscapeKeyDown={(event) => {
            if (raising) event.preventDefault();
          }}
          onInteractOutside={(event) => {
            if (raising) event.preventDefault();
          }}
        >
          <DefaultConfirmView
            key={lastAsked}
            target={lastAsked}
            temp={temp}
            ready={host !== null}
            pending={raising}
            onBack={closeConfirm}
            onConfirm={() => raise(lastAsked)}
          />
        </DialogContent>
      </Dialog>
    </PageSection>
  );
}

const DEFAULT_POLICY: SkillPolicyInfo = { lockedDown: false, requireSha: false, allowlistCount: 0 };

/**
 * Settings, Coding: the answer length, Work settings, standalone Skills (User & Project), and Marketplaces. The GitHub
 * CLI sign-in is in Integrations.
 */
export function CodingTab(): ReactElement {
  const [params, setSearchParams] = useSearchParams();
  const connection = useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const workConversations = useJson<{ conversations: ConversationRow[] }>('/chat/conversations?mode=work');
  const marketplacesQuery = useJson<MarketplacesResponse>('/skills/marketplaces');
  const [marketplacesOverride, setMarketplacesOverride] = useState<{
    connection: number;
    data: MarketplacesResponse;
  } | null>(null);

  const [scope, setScope] = useState<SkillScope>('user');
  const [selectedProject, setSelectedProject] = useState<string | null>(null);
  const [pickedProjects, setPickedProjects] = useState<string[]>([]);
  const [claudeCodeVersion, setClaudeCodeVersion] = useState(0);
  const [skillsRefreshVersion, setSkillsRefreshVersion] = useState(0);
  const [skillsMeta, setSkillsMeta] = useState<{ gitAvailable: boolean; policy: SkillPolicyInfo }>({
    gitAvailable: true,
    policy: DEFAULT_POLICY,
  });

  const [installOpen, setInstallOpen] = useState(false);
  const [installTab, setInstallTab] = useState<InstallSourceTab>('git');
  const [installMarketplace, setInstallMarketplace] = useState<string | undefined>(undefined);
  const [addMarketplaceOpen, setAddMarketplaceOpen] = useState(false);

  // Reset host-specific skills/marketplace selection and dialogs immediately on Remote Control host switch or reconnect.
  const [seenConnection, setSeenConnection] = useState(connection);
  if (seenConnection !== connection) {
    setSeenConnection(connection);
    setMarketplacesOverride(null);
    setSelectedProject(null);
    setPickedProjects([]);
    setSkillsMeta({ gitAvailable: true, policy: DEFAULT_POLICY });
    setInstallOpen(false);
    setInstallTab('git');
    setInstallMarketplace(undefined);
    setAddMarketplaceOpen(false);
  }

  // Support `?section=coding&install=skill` deep link.
  const installParam = params.get('install');
  useEffect(() => {
    if (installParam !== 'skill') return;
    setInstallTab('git');
    setInstallMarketplace(undefined);
    setInstallOpen(true);
    setSearchParams(
      (current) => {
        const next = new URLSearchParams(current);
        next.delete('install');
        return next;
      },
      { replace: true },
    );
  }, [installParam, setSearchParams]);

  const recentProjects = useMemo(() => {
    const fromWork = recentFolders(workConversations.data?.conversations ?? []);
    const merged: string[] = [];
    for (const folder of pickedProjects) {
      if (!merged.includes(folder)) merged.push(folder);
    }
    for (const folder of fromWork) {
      if (!merged.includes(folder)) merged.push(folder);
    }
    return merged;
  }, [pickedProjects, workConversations.data]);

  const effectiveProject = selectedProject ?? recentProjects[0] ?? null;
  const activeOverride =
    marketplacesOverride !== null && marketplacesOverride.connection === connection ? marketplacesOverride.data : null;
  const marketplacesData = activeOverride ?? marketplacesQuery.data;

  const rememberProject = useCallback((folder: string): void => {
    setPickedProjects((current) => (current.includes(folder) ? current : [folder, ...current]));
  }, []);

  const handleProjectChange = useCallback(
    (folder: string): void => {
      rememberProject(folder);
      setSelectedProject(folder);
    },
    [rememberProject],
  );

  const handleMetaChange = useCallback((next: { gitAvailable: boolean; policy: SkillPolicyInfo }): void => {
    setSkillsMeta((current) =>
      current.gitAvailable === next.gitAvailable &&
      current.policy.lockedDown === next.policy.lockedDown &&
      current.policy.requireSha === next.policy.requireSha &&
      current.policy.allowlistCount === next.policy.allowlistCount
        ? current
        : next,
    );
  }, []);

  const handleOpenInstall = useCallback((): void => {
    setInstallTab('git');
    setInstallMarketplace(undefined);
    setInstallOpen(true);
  }, []);

  const handleBrowseMarketplace = useCallback((name: string): void => {
    setInstallTab('marketplace');
    setInstallMarketplace(name);
    setInstallOpen(true);
  }, []);

  const handleInstalled = useCallback(
    (installedScope: SkillScope, installedProject: string | null): void => {
      setScope(installedScope);
      if (installedScope === 'project' && installedProject !== null) {
        rememberProject(installedProject);
        setSelectedProject(installedProject);
      }
      setSkillsRefreshVersion((value) => value + 1);
    },
    [rememberProject],
  );

  const handleMarketplaceDataChange = useCallback(
    (next: MarketplacesResponse): void => {
      setMarketplacesOverride({ connection, data: next });
    },
    [connection],
  );

  const handleMarketplaceReload = useCallback((): void => {
    setMarketplacesOverride(null);
    marketplacesQuery.reload();
  }, [marketplacesQuery]);

  return (
    <div className={styles.body}>
      <AnswersSection key={`answers-${connection}`} />
      <WorkSection onClaudeCodeChange={() => setClaudeCodeVersion((value) => value + 1)} />
      <SkillsSection
        key={`skills-${connection}`}
        scope={scope}
        onScopeChange={setScope}
        selectedProject={effectiveProject}
        onProjectChange={handleProjectChange}
        recentProjects={recentProjects}
        claudeCodeVersion={claudeCodeVersion}
        refreshVersion={skillsRefreshVersion}
        onOpenInstall={handleOpenInstall}
        onMetaChange={handleMetaChange}
      />
      <MarketplacesSection
        key={`marketplaces-${connection}`}
        data={marketplacesData}
        error={activeOverride === null ? marketplacesQuery.error : undefined}
        loading={activeOverride === null && marketplacesQuery.loading}
        onReload={handleMarketplaceReload}
        onDataChange={handleMarketplaceDataChange}
        onBrowse={handleBrowseMarketplace}
        addDialogOpen={addMarketplaceOpen}
        onAddDialogOpenChange={setAddMarketplaceOpen}
      />
      <InstallSkillDialog
        key={`install-${connection}`}
        open={installOpen}
        onOpenChange={setInstallOpen}
        initialScope={scope}
        initialProject={effectiveProject}
        recentProjects={recentProjects}
        initialTab={installTab}
        initialMarketplace={installMarketplace}
        marketplaces={marketplacesData}
        policy={skillsMeta.policy}
        gitAvailable={skillsMeta.gitAvailable}
        onOpenAddMarketplace={() => setAddMarketplaceOpen(true)}
        onRememberProject={rememberProject}
        onInstalled={handleInstalled}
      />
    </div>
  );
}
