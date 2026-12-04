import { ExternalLink, Info, Lock, Mail, TriangleAlert } from 'lucide-react';
import { type ReactElement, type ReactNode, useCallback, useEffect, useId, useRef, useState } from 'react';

import { GithubMark } from '../../components/arc-x/brand-mark/brand-mark';
import {
  ConnectorAction,
  ConnectorChecks,
  ConnectorFoot,
  ConnectorList,
  ConnectorRow,
  ConnectorToggle,
} from '../../components/arc-x/connector-list/connector-list';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Switch } from '../../components/arc/switch/switch';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { formatClock, formatRelativeTime } from '../../lib/format';
import { githubAuthChanged, githubRechecked } from '../../lib/github-refs';
import type { GhAuthState } from '../../lib/github-types';
import {
  cancelGmailSignIn,
  releaseInlineOutcome,
  reopenGmailSignIn,
  startGmailSignIn,
  useGmailConnect,
} from '../../lib/gmail-connect';
import { GMAIL } from '../../lib/gmail-strings';
import type { GmailState, GmailSwitchesInput } from '../../lib/gmail-types';
import { gmailPageView, SHOW_UNVERIFIED_NOTE, storeText } from '../../lib/gmail-view';
import { INTEGRATIONS } from '../../lib/integrations-strings';
import {
  type GithubExtra,
  githubHead,
  githubRowModel,
  githubStateWord,
  gmailChecks,
  type GmailRowModel,
  gmailRowModel,
  type GmailSignInView,
  signInChecks,
} from '../../lib/integrations-view';
import { SETTINGS } from '../../lib/settings-strings';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import { useChatHost } from '../chat/use-chat-host';
import styles from './integrations.module.css';
import settingsStyles from './settings.module.css';

const GH = SETTINGS.github;

function toggleName(name: string, state: string, open: boolean): string {
  return fill(open ? INTEGRATIONS.hideDetails : INTEGRATIONS.showDetails, { name, state });
}

/** Open while it shows details on its own; behind the toggle, it opens when a connection just finished. */
function useDetailsOpen(details: string): [boolean, (open: boolean) => void] {
  const [open, setOpen] = useState(false);
  const [was, setWas] = useState(details);
  if (was !== details) {
    setWas(details);
    setOpen(was === 'connecting' && details === 'account');
  }
  return [open, setOpen];
}

// ── Gmail ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/** One switch row: its title and note on the left, the switch on the right. */
function SwitchRow(props: {
  title: string;
  note: string;
  /** The note says what risk the switch's position takes: it leads with a warning mark. */
  warning?: boolean;
  checked: boolean;
  disabled: boolean;
  onChange: (value: boolean) => void;
}): ReactElement {
  const titleId = useId();
  const noteId = useId();
  return (
    <div className={styles.switchRow}>
      <div className={styles.switchText}>
        <span id={titleId} className={styles.switchTitle}>
          {props.title}
        </span>
        {props.warning === true ? (
          <span id={noteId} className={styles.warnNote} data-switch-warning="">
            <TriangleAlert size={12} strokeWidth={1.75} aria-hidden="true" className={styles.warnIcon} />
            <span>{props.note}</span>
          </span>
        ) : (
          <span id={noteId} className={styles.caption}>
            {props.note}
          </span>
        )}
      </div>
      <Switch
        aria-labelledby={titleId}
        aria-describedby={noteId}
        checked={props.checked}
        disabled={props.disabled}
        onCheckedChange={props.onChange}
      />
    </div>
  );
}

function WorkNotice(): ReactElement {
  return (
    <p className={styles.notice}>
      <Info size={12} aria-hidden="true" />
      <span>{storeText(GMAIL.workNotice)}</span>
    </p>
  );
}

/**
 * The account: what it may do, Allow sending when read only, the switches, when Google last answered, Disconnect. Ask
 * before web search follows the host state, so a card's Always allow shows here at once.
 */
function GmailAccount({ state }: { state: GmailState }): ReactElement {
  const view = gmailPageView(state);
  const email = state.email ?? '';
  const [pending, setPending] = useState<GmailSwitchesInput | null>(null);
  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  const write = async (input: GmailSwitchesInput): Promise<void> => {
    setPending(input);
    try {
      await mutate<GmailState>('PUT', '/gmail/switches', input);
    } catch {
      toast.error(GMAIL.switchFailed);
    } finally {
      if (active.current) setPending(null);
    }
  };

  const off = pending !== null || view === 'keychain-error' || view === 'no-read';
  const chat = pending?.useInChat ?? state.useInChat;
  const work = pending?.useInWork ?? state.useInWork;
  const askWeb = pending?.askBeforeWeb ?? state.askBeforeWeb;
  const checked =
    state.checkedAt === null ? GMAIL.notChecked : fill(GMAIL.checked, { when: formatRelativeTime(state.checkedAt) });

  return (
    <>
      <ConnectorChecks label={INTEGRATIONS.can} checks={gmailChecks(state)} />
      {view === 'read-only' ? (
        <div className={styles.inlineAction}>
          <span className={styles.caption}>{GMAIL.readOnlyText}</span>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={() => void startGmailSignIn('allow-send', false, 'inline')}
          >
            {GMAIL.allowSending}
          </Button>
        </div>
      ) : null}
      {view === 'keychain-error' ? <p className={styles.caption}>{GMAIL.keychainText}</p> : null}
      <div className={styles.switches}>
        <SwitchRow
          title={GMAIL.useInChat}
          note={GMAIL.useInChatNote}
          checked={chat}
          disabled={off}
          onChange={(useInChat) => void write({ useInChat })}
        />
        <SwitchRow
          title={GMAIL.useInWork}
          note={GMAIL.useInWorkNote}
          checked={work}
          disabled={off}
          onChange={(useInWork) => void write({ useInWork })}
        />
        <SwitchRow
          title={GMAIL.askBeforeWeb}
          note={askWeb ? GMAIL.askBeforeWebOn : GMAIL.askBeforeWebOff}
          warning={!askWeb}
          checked={askWeb}
          disabled={off}
          onChange={(askBeforeWeb) => void write({ askBeforeWeb })}
        />
        <WorkNotice />
      </div>
      <ConnectorFoot
        text={checked}
        remove={{
          label: GMAIL.disconnect,
          question: INTEGRATIONS.removeAccess,
          note: storeText(GMAIL.disconnectText),
          keepLabel: INTEGRATIONS.keep,
          confirmAriaLabel: fill(INTEGRATIONS.gmail.disconnectAria, { email }),
          onConfirm: async () => {
            try {
              await mutate<GmailState>('POST', '/gmail/disconnect');
            } catch (error) {
              toast.error(GMAIL.disconnectFailed);
              throw error;
            }
          },
        }}
      />
    </>
  );
}

/** A sign-in is open in the browser: what it asks for, Google's unverified-app warning, Copy link and Open again. */
function GmailConnecting({ signIn }: { signIn: GmailSignInView }): ReactElement {
  const { reopening, note } = useGmailConnect();
  const reopen = (): void => {
    // Without this window's flow (another window, or a reload) Open again starts the sign-in over, as Connect does.
    if (signIn.local) void reopenGmailSignIn();
    else void startGmailSignIn(signIn.purpose, false, 'inline');
  };
  return (
    <>
      <ConnectorChecks label={INTEGRATIONS.can} checks={signInChecks(signIn.purpose)} />
      {SHOW_UNVERIFIED_NOTE ? (
        <Alert tone="warning" title={GMAIL.unverifiedTitle}>
          {GMAIL.unverifiedText}
        </Alert>
      ) : null}
      {signIn.local && note !== null ? <p className={styles.caption}>{note}</p> : null}
      <ConnectorFoot
        text={signIn.authUrl === null ? GMAIL.dialogStarting : GMAIL.dialogWaiting}
        actions={
          <>
            <CopyButton value={signIn.authUrl ?? ''} label={GMAIL.copyLink} disabled={signIn.authUrl === null} />
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={signIn.authUrl === null}
              loading={reopening}
              onClick={reopen}
            >
              {GMAIL.openAgain}
            </Button>
          </>
        }
      />
    </>
  );
}

function gmailAction(
  model: GmailRowModel,
  open: boolean,
  detailsId: string,
  setOpen: (open: boolean) => void,
): ReactNode {
  const { action } = model;
  switch (action.kind) {
    case 'none':
      return null;
    case 'connect':
      return (
        <ConnectorAction
          tone="accent"
          label={INTEGRATIONS.connect}
          ariaLabel={INTEGRATIONS.gmail.connectAria}
          onClick={() => void startGmailSignIn('connect', false, 'inline')}
        />
      );
    case 'cancel':
      return (
        <ConnectorAction
          label={INTEGRATIONS.cancel}
          ariaLabel={INTEGRATIONS.gmail.cancelAria}
          onClick={() => {
            if (model.signIn?.local === true) cancelGmailSignIn();
            else void mutate('POST', '/gmail/connect/cancel').catch(() => {});
          }}
        />
      );
    case 'retry':
      return (
        <ConnectorAction
          tone="accent"
          label={INTEGRATIONS.retry}
          ariaLabel={INTEGRATIONS.gmail.retryAria}
          onClick={() => void startGmailSignIn(action.purpose, false, 'inline')}
        />
      );
    case 'connect-again':
      return (
        <ConnectorAction
          tone="accent"
          label={INTEGRATIONS.connectAgain}
          ariaLabel={INTEGRATIONS.gmail.connectAgainAria}
          onClick={() => void startGmailSignIn('connect', action.reconnect, 'inline')}
        />
      );
    case 'finish-disconnect':
      return (
        <ConnectorAction
          tone="accent"
          label={INTEGRATIONS.retry}
          ariaLabel={INTEGRATIONS.gmail.finishAria}
          onClick={() =>
            void mutate<GmailState>('POST', '/gmail/disconnect').catch(() => toast.error(GMAIL.disconnectFailed))
          }
        />
      );
    case 'toggle':
      return (
        <ConnectorToggle
          label={action.ok ? INTEGRATIONS.connected : INTEGRATIONS.details}
          ariaLabel={toggleName(
            INTEGRATIONS.gmail.name,
            action.ok ? INTEGRATIONS.connected : INTEGRATIONS.gmail.stateError,
            open,
          )}
          ok={action.ok}
          open={open}
          controls={detailsId}
          onToggle={() => setOpen(!open)}
        />
      );
  }
}

const GMAIL_MARK = <Mail size={18} strokeWidth={1.75} />;

function GmailRow(): ReactElement {
  const detailsId = useId();
  const fetched = useJson<GmailState>('/gmail');
  const { reload } = fetched;
  // The host pushes every change; the read covers the time before its first state, and reads the secret store again.
  const live = useChatHost().state?.gmail;
  const state = live ?? fetched.data;
  const { flow, origin } = useGmailConnect();

  const onFocus = useCallback((): void => reload(), [reload]);
  useEffect(() => {
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, [onFocus]);
  useEffect(() => releaseInlineOutcome, []);

  const model = state === undefined ? null : gmailRowModel(state, flow, origin);
  const [toggled, setToggled] = useDetailsOpen(model?.details ?? 'none');

  if (state === undefined || model === null) {
    const failed = fetched.error !== undefined;
    return (
      <ConnectorRow
        name={INTEGRATIONS.gmail.name}
        mark={GMAIL_MARK}
        line={failed ? { text: GMAIL.loadError, tone: 'error' } : { text: INTEGRATIONS.checking, tone: 'live' }}
        actionKey={failed ? 'load-failed' : 'loading'}
        settled={failed}
        action={failed ? <ConnectorAction tone="accent" label={GMAIL.tryAgain} onClick={reload} /> : null}
        detailsId={detailsId}
        open={false}
      />
    );
  }

  const open = model.details === 'connecting' || (model.details === 'account' && toggled);
  const details =
    model.details === 'connecting' && model.signIn !== null ? (
      <GmailConnecting signIn={model.signIn} />
    ) : model.details === 'account' ? (
      <GmailAccount state={state} />
    ) : undefined;
  return (
    <ConnectorRow
      name={INTEGRATIONS.gmail.name}
      mark={GMAIL_MARK}
      line={model.line}
      actionKey={model.key}
      action={gmailAction(model, open, detailsId, setToggled)}
      notice={model.notice}
      progress={model.progress}
      detailsId={detailsId}
      open={open}
      details={details}
    />
  );
}

// ── GitHub ────────────────────────────────────────────────────────────────────────────────────────────────────────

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

function Extra({ extra }: { extra: GithubExtra }): ReactNode {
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

const GITHUB_MARK = <GithubMark size={16} />;

function GithubRow(): ReactElement {
  const detailsId = useId();
  const auth = useJson<GhAuthState>('/github/auth');
  const [rechecked, setRechecked] = useState<GhAuthState | null>(null);
  const [checking, setChecking] = useState(false);
  const [recheckFailed, setRecheckFailed] = useState(false);
  const state = newest(auth.data, rechecked);
  const model = githubRowModel(state, auth.error !== undefined, checking);
  const [toggled, setToggled] = useDetailsOpen(model.details);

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

  // With no state the line says it; with one, the row keeps it and says the app did not answer.
  const unreachable = state !== undefined && (recheckFailed || (auth.error !== undefined && rechecked === null));
  const open = model.details === 'fix' || (model.details === 'account' && toggled);
  const recheckButton = (
    <ConnectorAction
      tone={model.details === 'account' ? 'quiet' : 'accent'}
      label={checking ? GH.checking : GH.recheck}
      ariaLabel={INTEGRATIONS.github.recheckAria}
      loading={checking}
      onClick={recheck}
    />
  );

  let action: ReactNode = null;
  if (model.action === 'recheck') action = recheckButton;
  else if (model.action === 'toggle' && state !== undefined)
    action = (
      <ConnectorToggle
        label={INTEGRATIONS.connected}
        ariaLabel={toggleName(INTEGRATIONS.github.name, githubStateWord(state), open)}
        ok
        open={open}
        controls={detailsId}
        onToggle={() => setToggled(!open)}
      />
    );

  let details: ReactNode;
  if (state !== undefined && model.details === 'account') {
    details = (
      <>
        <ConnectorChecks label={INTEGRATIONS.can} checks={[INTEGRATIONS.github.can]} />
        <p className={styles.caption}>{GH.description}</p>
        <KeyValue layout="rows" ariaLabel={GH.rows.label} items={rowsOf(state)} />
        <ConnectorFoot text={INTEGRATIONS.github.signOut} actions={recheckButton} />
      </>
    );
  } else if (state !== undefined && model.details === 'fix') {
    details = (
      <>
        <Extra extra={githubHead(state).extra} />
        <p className={styles.caption}>{GH.description}</p>
        <KeyValue layout="rows" ariaLabel={GH.rows.label} items={rowsOf(state)} />
      </>
    );
  }

  return (
    <ConnectorRow
      name={INTEGRATIONS.github.name}
      mark={GITHUB_MARK}
      line={model.line}
      actionKey={model.action}
      action={action}
      notice={unreachable ? GH.sentences.unreachable : undefined}
      settled={model.key !== 'loading'}
      detailsId={detailsId}
      open={open}
      details={details}
    />
  );
}

/** Settings, Integrations: Gmail and the GitHub CLI sign-in, one row each. */
export function IntegrationsTab(): ReactElement {
  return (
    <div className={settingsStyles.body}>
      <PageSection title={INTEGRATIONS.title} description={INTEGRATIONS.description}>
        <ConnectorList
          label={INTEGRATIONS.label}
          footer={
            <>
              <Lock size={14} strokeWidth={1.75} aria-hidden="true" />
              <span>{INTEGRATIONS.footer}</span>
            </>
          }
        >
          <GmailRow />
          <GithubRow />
        </ConnectorList>
      </PageSection>
    </div>
  );
}
