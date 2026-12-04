import { ExternalLink } from 'lucide-react';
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
import { ChoiceCard } from '../../components/arc-x/choice-card/choice-card';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { MorphLoader } from '../../components/arc-x/morph-loader/morph-loader';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Alert } from '../../components/arc/alert/alert';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { Switch } from '../../components/arc/switch/switch';
import { DashboardApiError, mutate } from '../../lib/api';
import { CHAT, fill } from '../../lib/chat-strings';
import type { PermissionMode } from '../../lib/chat-types';
import { errMessage } from '../../lib/errors';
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
import { ICONS } from '../chat/work/permission-mode';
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

const PUT_PATH = '/chat/work/settings';
const MODES: readonly PermissionMode[] = ['ask', 'auto', 'bypass'];

/** A mode's note with no conversation: the mode menu's words, for the Work folder (Auto: and the temp folder). */
function defaultNote(mode: PermissionMode, temp: string | null): string {
  const notes = CHAT.permission.notes;
  if (mode === 'auto' && temp !== null) return fill(notes.autoTemp, { folder: WORK.theFolder, temp });
  return fill(notes[mode], { folder: WORK.theFolder });
}

/** What a raised default allows: the sentences of the conversation's confirm for that mode, with no folder name. */
function DefaultConfirmLines(props: { target: 'auto' | 'bypass'; temp: string | null }): ReactElement {
  const p = CHAT.permission;
  const folder = WORK.theFolder;
  const lines: ReactNode[] = [];
  if (props.target === 'auto') {
    const a = p.auto;
    const place = props.temp === null ? folder : fill(p.orTemp, { folder, temp: props.temp });
    lines.push(fill(a.line1, { place }));
    if (props.temp !== null) lines.push(fill(a.temp, { temp: props.temp }));
    lines.push(fill(a.line2, { place }), fill(a.line3, { folder }));
    lines.push(
      <>
        {`${a.line4Start} `}
        <code>{a.line4Code}</code>
        {` ${a.line4End}`}
      </>,
    );
  } else {
    const b = p.bypass;
    lines.push(fill(b.line1, { folder }), b.line2, b.line3, b.line4);
  }
  lines.push(WORK.defaultConfirm.after);
  return (
    <div className={styles.confirmLines}>
      {lines.map((line, index) => (
        <p key={index} className={styles.groupDescription}>
          {line}
        </p>
      ))}
    </div>
  );
}

/**
 * The confirm of a raised default, as strong as a conversation's: its action counts a press only when it is a trusted
 * event of the user and the text it confirms has been on screen for {@link CARD_ARM_MS}; any change of that text
 * starts the clock again. Mount it with `key={target}` so each target has a clock of its own.
 */
function DefaultConfirmView(props: {
  target: 'auto' | 'bypass';
  temp: string | null;
  /** The id of the lead sentence, which describes the dialog. */
  leadId: string;
  working: boolean;
  error: string | null;
  onBack: () => void;
  onConfirm: () => void;
}): ReactElement {
  const shownAt = useRef<number | null>(null);
  useLayoutEffect(() => {
    shownAt.current = performance.now();
  }, [props.target, props.temp, props.error]);
  const press = (event: MouseEvent<HTMLButtonElement>): void => {
    if (event.nativeEvent.isTrusted !== true) return;
    if (shownAt.current === null || event.timeStamp - shownAt.current < CARD_ARM_MS) return;
    props.onConfirm();
  };
  const mode = CHAT.permission.modes[props.target];
  const c = WORK.defaultConfirm;
  return (
    <div className={styles.confirmBody}>
      <p id={props.leadId} className={styles.groupDescription}>
        {fill(c.lead, { mode })}
      </p>
      <DefaultConfirmLines target={props.target} temp={props.temp} />
      {props.error !== null ? (
        <Alert tone="danger" title={c.failed}>
          {props.error}
        </Alert>
      ) : null}
      <div className={styles.confirmFooter}>
        <Button type="button" variant="ghost" size="md" disabled={props.working} onClick={props.onBack}>
          {CHAT.permission.back}
        </Button>
        <Button
          type="button"
          variant={props.target === 'bypass' ? 'danger' : 'primary'}
          size="md"
          loading={props.working}
          onClick={press}
        >
          {props.working ? c.working : fill(c.confirm, { mode })}
        </Button>
      </div>
    </div>
  );
}

function WorkSection(): ReactElement {
  const titleId = useId();
  const noteId = useId();
  const defaultTitleId = useId();
  const defaultNoteId = useId();
  const confirmLeadId = useId();
  const work = useJson<WorkSettings>(PUT_PATH);
  const host = useChatHost().state;
  const [saved, setSaved] = useState<WorkSettings | null>(null);
  const [asked, setAsked] = useState<'auto' | 'bypass' | null>(null);
  const [working, setWorking] = useState(false);
  const [raiseError, setRaiseError] = useState<string | null>(null);
  const [lastAsked, setLastAsked] = useState<'auto' | 'bypass'>('auto');
  if (asked !== null && asked !== lastAsked) setLastAsked(asked);
  const shown = saved ?? work.data ?? null;
  // The host's stream says the default as it is now, a change from another window included.
  const current: PermissionMode | null = host?.permissionDefault ?? shown?.defaultPermissionMode ?? null;
  const temp = host?.tempRoot ?? null;

  const saveClaudeCode = (claudeCode: boolean): void => {
    const before = shown;
    if (shown !== null) setSaved({ ...shown, claudeCode });
    mutate<WorkSettings>('PUT', PUT_PATH, { claudeCode }).then(setSaved, () => {
      setSaved(before);
      toast.error(WORK.saveFailed);
    });
  };

  const pickDefault = (value: string): void => {
    const target = MODES.find((mode) => mode === value);
    if (target === undefined || current === null || target === current) return;
    if (modeRank(target) > modeRank(current)) {
      if (target !== 'ask') setAsked(target);
      return;
    }
    mutate<WorkSettings>('PUT', PUT_PATH, { defaultPermissionMode: target }).then(setSaved, () => {
      toast.error(WORK.defaultSaveFailed);
      work.reload();
    });
  };

  const closeConfirm = (): void => {
    if (working) return;
    setAsked(null);
    setRaiseError(null);
  };

  const raise = (target: 'auto' | 'bypass'): void => {
    if (working) return;
    setWorking(true);
    setRaiseError(null);
    mutate<WorkSettings>('PUT', PUT_PATH, { defaultPermissionMode: target, up: true }).then(
      (next) => {
        setSaved(next);
        setWorking(false);
        setAsked(null);
      },
      (err: unknown) => {
        work.reload();
        const changed = err instanceof DashboardApiError && err.reason === 'mode-changed';
        setRaiseError(changed ? WORK.defaultConfirm.changed : errMessage(err));
        setWorking(false);
      },
    );
  };

  // A confirm the default reached meanwhile (another window) is stale: it closes.
  const reached = asked !== null && current !== null && modeRank(current) >= modeRank(asked);
  useEffect(() => {
    if (reached && !working) {
      setAsked(null);
      setRaiseError(null);
    }
  }, [reached, working]);

  const confirmMode = CHAT.permission.modes[lastAsked];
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
            <div className={styles.choiceRow}>
              <div className={styles.toggleText}>
                <span id={defaultTitleId} className={styles.toggleTitle}>
                  {WORK.defaultMode}
                </span>
                <p id={defaultNoteId} className={styles.groupDescription}>
                  {WORK.defaultModeNote}
                </p>
              </div>
              <div
                role="radiogroup"
                aria-labelledby={defaultTitleId}
                aria-describedby={defaultNoteId}
                className={styles.choiceGrid}
              >
                {MODES.map((mode) => (
                  <ChoiceCard
                    key={mode}
                    name={`${defaultTitleId}-mode`}
                    value={mode}
                    checked={current === mode}
                    loading={current === null}
                    onChange={pickDefault}
                    ariaLabel={CHAT.permission.modes[mode]}
                    describedBy={`${defaultTitleId}-${mode}`}
                    descriptionId={`${defaultTitleId}-${mode}`}
                    media={ICONS[mode]}
                    title={CHAT.permission.modes[mode]}
                    description={defaultNote(mode, temp)}
                  />
                ))}
              </div>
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
          title={fill(WORK.defaultConfirm.title, { mode: confirmMode })}
          aria-describedby={confirmLeadId}
          onEscapeKeyDown={(event) => {
            if (working) event.preventDefault();
          }}
          onInteractOutside={(event) => {
            if (working) event.preventDefault();
          }}
        >
          <DefaultConfirmView
            key={lastAsked}
            target={lastAsked}
            temp={temp}
            leadId={confirmLeadId}
            working={working}
            error={raiseError}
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
