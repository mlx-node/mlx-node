import { ExternalLink } from 'lucide-react';
import { AnimatePresence, motion, type Transition } from 'motion/react';
import {
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';

import { GithubMark } from '../../components/arc-x/brand-mark/brand-mark';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { MorphLoader } from '../../components/arc-x/morph-loader/morph-loader';
import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { motionTokens } from '../../components/arc/motion-tokens';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Switch } from '../../components/arc/switch/switch';
import { DashboardApiError, mutate } from '../../lib/api';
import { CHAT, fill } from '../../lib/chat-strings';
import type { PermissionMode } from '../../lib/chat-types';
import { formatClock } from '../../lib/format';
import { githubAuthChanged, githubRechecked } from '../../lib/github-refs';
import type { GhAuthState } from '../../lib/github-types';
import { modeRank } from '../../lib/permission-text';
import { SETTINGS } from '../../lib/settings-strings';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import { useChatHost } from '../chat/use-chat-host';
import { CARD_ARM_MS } from '../chat/work/permission';
import { ICONS, modeNote } from '../chat/work/permission-mode';
import modeStyles from '../chat/work/permission-mode.module.css';
import styles from './settings.module.css';

const GH = SETTINGS.github;
const WORK = SETTINGS.work;

/** What sits under the sentence: a command to run in a terminal, or the link to get `gh`. */
type HeadExtra = { command: string } | 'get-cli' | null;

interface Head {
  badge: ReactNode;
  sentence: string;
  extra: HeadExtra;
}

function headOf(state: GhAuthState): Head {
  switch (state.kind) {
    case 'signed-in':
      return {
        badge: (
          <Badge tone="success" dot>
            {GH.badges.signedIn}
          </Badge>
        ),
        sentence: GH.sentences.signedIn,
        extra: null,
      };
    case 'signed-out':
      if (state.reason === 'bad-token') {
        return {
          badge: (
            <Badge tone="warning" dot>
              {GH.badges.signedOut}
            </Badge>
          ),
          sentence:
            state.login === null ? GH.sentences.badTokenNoLogin : fill(GH.sentences.badToken, { login: state.login }),
          extra: { command: GH.loginCommand },
        };
      }
      return {
        badge: <Badge outline>{GH.badges.signedOut}</Badge>,
        sentence: GH.sentences.noAccount,
        extra: { command: GH.loginCommand },
      };
    case 'not-installed':
      return {
        badge: <Badge outline>{GH.badges.notInstalled}</Badge>,
        sentence: GH.sentences.notInstalled,
        extra: 'get-cli',
      };
    case 'outdated':
      return {
        badge: (
          <Badge tone="warning" dot>
            {GH.badges.outdated}
          </Badge>
        ),
        sentence: GH.sentences.outdated,
        extra: 'get-cli',
      };
    case 'error': {
      const badge = (
        <Badge tone="danger" dot>
          {GH.badges.failed}
        </Badge>
      );
      if (state.reason === 'timeout') return { badge, sentence: GH.sentences.timeout, extra: null };
      if (state.reason === 'unreadable') {
        return { badge, sentence: GH.sentences.unreadable, extra: { command: GH.statusCommand } };
      }
      return { badge, sentence: GH.sentences.failed, extra: { command: GH.statusCommand } };
    }
  }
}

function rowsOf(state: GhAuthState): KeyValueItem[] {
  const rows: KeyValueItem[] = [];
  if (state.login !== null) {
    rows.push({ key: 'account', label: GH.rows.account, value: fill(GH.rows.accountValue, { login: state.login }) });
  }
  if (state.path !== null) {
    rows.push({
      key: 'command',
      label: GH.rows.command,
      value: <PathText path={state.path} />,
      mono: true,
      copy: state.path,
    });
  }
  if (state.version !== null) rows.push({ key: 'version', label: GH.rows.version, value: state.version });
  rows.push({
    key: 'checked',
    label: GH.rows.checked,
    value: formatClock(state.checkedAt, true),
    hint: state.kind === 'error' ? GH.rows.retried : GH.rows.kept,
  });
  return rows;
}

const LOADING_ROWS: KeyValueItem[] = [
  { key: 'account', label: GH.rows.account, value: null },
  { key: 'command', label: GH.rows.command, value: null },
  { key: 'version', label: GH.rows.version, value: null },
  { key: 'checked', label: GH.rows.checked, value: null },
];

function Extra({ extra }: { extra: HeadExtra }): ReactNode {
  if (extra === null) return null;
  if (extra === 'get-cli') {
    return (
      <p className={styles.command}>
        <a className="link inline-flex items-center gap-1" href={GH.getCliUrl} target="_blank" rel="noreferrer">
          {GH.getCli}
          <ExternalLink size={12} aria-hidden="true" />
        </a>
      </p>
    );
  }
  return (
    <div className={styles.command}>
      <code>{extra.command}</code>
      <CopyButton value={extra.command} label={GH.copyCommand} />
    </div>
  );
}

/** The newer of the state the page read and the one a Recheck returned. */
function newest(read: GhAuthState | undefined, rechecked: GhAuthState | null): GhAuthState | undefined {
  if (rechecked === null) return read;
  if (read === undefined) return rechecked;
  return read.checkedAt > rechecked.checkedAt ? read : rechecked;
}

function GithubSection(): ReactElement {
  const titleId = useId();
  const auth = useJson<GhAuthState>('/github/auth');
  const [rechecked, setRechecked] = useState<GhAuthState | null>(null);
  const [checking, setChecking] = useState(false);
  const [recheckFailed, setRecheckFailed] = useState(false);
  const state = newest(auth.data, rechecked);

  useEffect(() => {
    if (state !== undefined) githubAuthChanged(state);
  }, [state]);

  const recheck = (): void => {
    if (checking) return;
    setChecking(true);
    setRecheckFailed(false);
    mutate<GhAuthState>('POST', '/github/auth/recheck').then(
      (next) => {
        githubRechecked(next);
        setRechecked(next);
        setChecking(false);
      },
      () => {
        setRecheckFailed(true);
        setChecking(false);
      },
    );
  };

  const head: Head =
    state !== undefined
      ? headOf(state)
      : auth.error !== undefined
        ? {
            badge: (
              <Badge tone="danger" dot>
                {GH.badges.failed}
              </Badge>
            ),
            sentence: '',
            extra: null,
          }
        : {
            badge: (
              <Badge icon={<MorphLoader status="loading" size={14} />}>
                <LiveLabel active>{GH.badges.checking}</LiveLabel>
              </Badge>
            ),
            sentence: GH.sentences.checking,
            extra: null,
          };
  const unreachable =
    state === undefined ? auth.error !== undefined : recheckFailed || (auth.error !== undefined && rechecked === null);

  return (
    <PageSection
      title={GH.title}
      description={GH.description}
      actions={
        <Button variant="secondary" loading={checking} onClick={recheck}>
          {checking ? GH.checking : GH.recheck}
        </Button>
      }
    >
      <section className={styles.group} aria-labelledby={titleId} aria-busy={checking || undefined}>
        <div className={styles.groupHead} role="status" aria-live="polite">
          <div className={styles.groupHeadRow}>
            <span className={styles.mark}>
              <GithubMark size={16} />
            </span>
            <h3 id={titleId} className={styles.groupTitle}>
              {GH.group}
            </h3>
            <span className={styles.groupBadge}>{head.badge}</span>
          </div>
          {head.sentence === '' ? null : <p className={styles.groupDescription}>{head.sentence}</p>}
        </div>
        {unreachable ? (
          <p className={styles.groupAlert} role="alert">
            {GH.sentences.unreachable}
          </p>
        ) : null}
        <Extra extra={head.extra} />
        {state !== undefined || auth.error === undefined ? (
          <div className={styles.rowsBody}>
            <KeyValue
              layout="rows"
              ariaLabel={GH.rows.label}
              loading={state === undefined}
              items={state === undefined ? LOADING_ROWS : rowsOf(state)}
            />
          </div>
        ) : null}
      </section>
    </PageSection>
  );
}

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

function WorkSection(): ReactElement {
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
    mutate<WorkSettings>('PUT', PUT_PATH, { claudeCode }).then(setSaved, () => {
      setSaved(before);
      toast.error(WORK.saveFailed);
    });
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

/** Settings, Coding: the GitHub CLI sign-in that GitHub link chips use, Claude Code in Work and Work's default mode. */
export function CodingTab(): ReactElement {
  return (
    <div className={styles.body}>
      <GithubSection />
      <WorkSection />
    </div>
  );
}
