import { CircleAlert, ExternalLink, Laptop, Lock, Mail, Monitor, Plus, TriangleAlert } from 'lucide-react';
import { AnimatePresence, motion, type Transition } from 'motion/react';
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
import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { RouteLine } from '../../components/arc-x/route-line/route-line';
import { Rule } from '../../components/arc-x/rule/rule';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Switch } from '../../components/arc/switch/switch';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { formatClock, formatRelativeTime } from '../../lib/format';
import { githubAuthChanged, githubRechecked } from '../../lib/github-refs';
import type { GhAuthAnswer, GhAuthState } from '../../lib/github-types';
import {
  cancelGmailSignIn,
  releaseInlineOutcome,
  reopenGmailSignIn,
  startGmailSignIn,
  useGmailConnect,
} from '../../lib/gmail-connect';
import { GMAIL } from '../../lib/gmail-strings';
import { GMAIL_ACCOUNTS_MAX, type GmailAccount, type GmailState, type GmailSwitchesInput } from '../../lib/gmail-types';
import { SHOW_UNVERIFIED_NOTE, storeText } from '../../lib/gmail-view';
import { deviceIconKind, useHostFormFactor } from '../../lib/host-form-factor';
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
  type GmailSlot,
  signInChecks,
} from '../../lib/integrations-view';
import { hostOs } from '../../lib/platform';
import { useRemoteSnapshot } from '../../lib/remote';
import { SETTINGS } from '../../lib/settings-strings';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import { useChatHost } from '../chat/use-chat-host';
import { IMessageRow } from './imessage-row';
import styles from './integrations.module.css';
import { OnePasswordRow } from './onepassword-row';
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
    setOpen(was === 'connecting' && (details === 'account' || details === 'accounts'));
  }
  return [open, setOpen];
}

// ── Gmail ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/** One switch row: its title and note on the left, the switch on the right. */
export function SwitchRow(props: {
  title: string;
  note: string;
  /** The switch's own name when the title repeats (one per account). */
  ariaLabel?: string;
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
        aria-label={props.ariaLabel}
        aria-labelledby={props.ariaLabel === undefined ? titleId : undefined}
        aria-describedby={noteId}
        checked={props.checked}
        disabled={props.disabled}
        onCheckedChange={props.onChange}
      />
    </div>
  );
}

/**
 * Portato's promise about the mail, first in the details: the route the mail takes, drawn, then the same in words.
 * What can take mail further has its own place below: Ask before web search, and the note on Work.
 */
function MailPromise(): ReactElement {
  const DeviceIcon = deviceIconKind(hostOs(), useHostFormFactor()) === 'laptop' ? Laptop : Monitor;
  return (
    <div className={styles.promise} role="note">
      <RouteLine
        from={{ icon: <DeviceIcon size={14} strokeWidth={1.75} />, label: storeText(GMAIL.routeDevice) }}
        to={{ icon: <Mail size={14} strokeWidth={1.75} />, label: GMAIL.routeGoogle }}
      />
      <div className={styles.promiseText}>
        <p className={styles.promiseTitle}>{GMAIL.deviceTitle}</p>
        <p className={styles.caption}>{storeText(GMAIL.deviceText)}</p>
      </div>
    </div>
  );
}

/** A switch write: busy until the reply, a toast when it fails. */
function useSwitchWrite(): [GmailSwitchesInput | null, (input: GmailSwitchesInput) => void] {
  const [pending, setPending] = useState<GmailSwitchesInput | null>(null);
  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);
  const write = (input: GmailSwitchesInput): void => {
    setPending(input);
    mutate<GmailState>('PUT', '/gmail/switches', input).then(
      () => {
        if (active.current) setPending(null);
      },
      () => {
        toast.error(GMAIL.switchFailed);
        if (active.current) setPending(null);
      },
    );
  };
  return [pending, write];
}

/** Opens and closes with the height spring; its content rises in with the reveal motion. */
function Collapse({ children }: { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const height: Transition = still
    ? { duration: 0 }
    : {
        height: motionX.spring.expand,
        opacity: { duration: motionX.reveal.duration, ease: [...motionX.reveal.ease] },
        y: { duration: motionX.reveal.duration, ease: [...motionX.reveal.ease] },
      };
  return (
    <motion.div
      className={styles.collapse}
      initial={{ height: 0, opacity: 0, y: still ? 0 : motionX.reveal.rise }}
      animate={{ height: 'auto', opacity: 1, y: 0 }}
      exit={{ height: 0, opacity: 0, y: 0 }}
      transition={height}
    >
      {children}
    </motion.div>
  );
}

/** A sign-in is open in the browser: what it asks for, Google's unverified-app warning, Copy link and Open again. */
function GmailConnecting({ signIn, cancel }: { signIn: GmailSignInView; cancel?: ReactNode }): ReactElement {
  const { reopening, note } = useGmailConnect();
  const reopen = (): void => {
    // Without this window's flow (another window, or a reload) Open again starts the sign-in over, as Connect does.
    if (signIn.local) void reopenGmailSignIn();
    else void startGmailSignIn(signIn.purpose, signIn.account, 'inline');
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
            {cancel}
          </>
        }
      />
    </>
  );
}

function cancelSignIn(signIn: GmailSignInView): void {
  if (signIn.local) cancelGmailSignIn();
  else void mutate('POST', '/gmail/connect/cancel').catch(() => {});
}

/** The sign-in of a slot, or how it ended with Retry. */
function SlotBody({ slot }: { slot: GmailSlot }): ReactElement | null {
  if (slot.signIn !== null) {
    const signIn = slot.signIn;
    return (
      <GmailConnecting
        signIn={signIn}
        cancel={
          <ConnectorAction
            label={INTEGRATIONS.cancel}
            ariaLabel={INTEGRATIONS.gmail.cancelAria}
            onClick={() => cancelSignIn(signIn)}
          />
        }
      />
    );
  }
  if (slot.outcome === null) return null;
  const { purpose } = slot.outcome;
  return (
    <div className={styles.inlineAction}>
      <p className={styles.errorCaption} role="alert">
        <CircleAlert size={12} strokeWidth={1.75} aria-hidden="true" />
        <span>{slot.outcome.text}</span>
      </p>
      <ConnectorAction
        tone="accent"
        label={INTEGRATIONS.retry}
        ariaLabel={INTEGRATIONS.gmail.retryAria}
        onClick={() => void startGmailSignIn(purpose, slot.account, 'inline')}
      />
    </div>
  );
}

/** A caption with one action on its right: Allow sending, Connect again. */
export function InlineAction(props: {
  text: string;
  label: string;
  ariaLabel: string;
  disabled: boolean;
  onClick: () => void;
}): ReactElement {
  return (
    <div className={styles.inlineAction}>
      <span className={styles.caption}>{props.text}</span>
      <Button
        type="button"
        variant="secondary"
        size="sm"
        aria-label={props.ariaLabel}
        disabled={props.disabled}
        onClick={props.onClick}
      >
        {props.label}
      </Button>
    </div>
  );
}

/**
 * One account: its address and Disconnect, what it may do (or what keeps it off, with its action), its switches and
 * when Google last answered for it. A sign-in for it shows here in place of its action.
 */
function GmailAccountBlock(props: {
  account: GmailAccount;
  /** The slot's sign-in or outcome is this account's. */
  slot: GmailSlot | null;
  /** A sign-in is open: no other may start here. */
  signingIn: boolean;
}): ReactElement {
  const { account, slot, signingIn } = props;
  const { email } = account;
  const [pending, write] = useSwitchWrite();
  const ended = account.status === 'access-ended';
  const keychain = account.status === 'keychain-error';
  const noRead = account.status === 'connected' && !account.canRead;
  const off = pending !== null || keychain || noRead;
  const chat = pending?.useInChat ?? account.useInChat;
  const work = pending?.useInWork ?? account.useInWork;
  const personal = pending?.useInPersonal ?? account.useInPersonal;
  const signInAgain = (): void => void startGmailSignIn('connect', email, 'inline');

  let state: ReactNode;
  if (slot !== null) state = <SlotBody slot={slot} />;
  else if (ended)
    state = (
      <InlineAction
        text={GMAIL.accountEndedText}
        label={INTEGRATIONS.connectAgain}
        ariaLabel={fill(INTEGRATIONS.gmail.accountConnectAgainAria, { email })}
        disabled={signingIn}
        onClick={signInAgain}
      />
    );
  else if (keychain) state = <p className={styles.caption}>{storeText(GMAIL.accountKeychainText)}</p>;
  else if (noRead)
    state = (
      <InlineAction
        text={GMAIL.accountNoReadText}
        label={INTEGRATIONS.connectAgain}
        ariaLabel={fill(INTEGRATIONS.gmail.accountConnectAgainAria, { email })}
        disabled={signingIn}
        onClick={signInAgain}
      />
    );
  else
    state = (
      <>
        <ConnectorChecks
          label={fill(INTEGRATIONS.gmail.checksAria, { email })}
          checks={gmailChecks(account)}
          layout="line"
        />
        {account.canSend ? null : (
          <InlineAction
            text={GMAIL.readOnlyText}
            label={GMAIL.allowSending}
            ariaLabel={fill(INTEGRATIONS.gmail.allowSendingAria, { email })}
            disabled={signingIn}
            onClick={() => void startGmailSignIn('allow-send', email, 'inline')}
          />
        )}
      </>
    );

  return (
    <div className={styles.account}>
      <ConnectorFoot
        placement="head"
        text={<span className={styles.accountEmail}>{email}</span>}
        remove={{
          label: GMAIL.disconnect,
          question: INTEGRATIONS.removeAccess,
          note: storeText(GMAIL.disconnectText),
          keepLabel: INTEGRATIONS.keep,
          confirmAriaLabel: fill(INTEGRATIONS.gmail.disconnectAria, { email }),
          onConfirm: async () => {
            try {
              await mutate<GmailState>('POST', '/gmail/disconnect', { account: email });
            } catch (error) {
              toast.error(GMAIL.disconnectFailed);
              throw error;
            }
          },
        }}
      />
      {state}
      {ended ? null : (
        <>
          <div className={styles.switches}>
            <SwitchRow
              title={GMAIL.useInChat}
              note={GMAIL.useInChatNote}
              ariaLabel={fill(INTEGRATIONS.gmail.useInChatAria, { email })}
              checked={chat}
              disabled={off}
              onChange={(useInChat) => write({ account: email, useInChat })}
            />
            <SwitchRow
              title={GMAIL.useInWork}
              note={GMAIL.useInWorkNote}
              ariaLabel={fill(INTEGRATIONS.gmail.useInWorkAria, { email })}
              checked={work}
              disabled={off}
              onChange={(useInWork) => write({ account: email, useInWork })}
            />
            <SwitchRow
              title={GMAIL.useInPersonal}
              note={GMAIL.useInPersonalNote}
              ariaLabel={fill(INTEGRATIONS.gmail.useInPersonalAria, { email })}
              checked={personal}
              disabled={off}
              onChange={(useInPersonal) => write({ account: email, useInPersonal })}
            />
          </div>
          <p className={styles.caption}>
            {account.checkedAt === null
              ? GMAIL.notChecked
              : fill(GMAIL.checked, { when: formatRelativeTime(account.checkedAt) })}
          </p>
        </>
      )}
      <Rule />
    </div>
  );
}

const ADD_MARK = <Plus size={16} strokeWidth={1.75} aria-hidden="true" />;

/**
 * The details with accounts: the promise about the mail, one block per account, then Add another account (or its
 * sign-in), then Ask before web search for all accounts and the note on Work. Ask before web search follows the host
 * state, so a card's Always allow shows here at once.
 */
function GmailAccounts({ state, slot }: { state: GmailState; slot: GmailSlot | null }): ReactElement {
  const [pending, write] = useSwitchWrite();
  const signingIn = slot !== null && slot.signIn !== null;
  const full = state.accounts.length >= GMAIL_ACCOUNTS_MAX;
  const askWeb = pending?.askBeforeWeb ?? state.askBeforeWeb;
  const addSlot = slot !== null && (slot.account === null || !state.accounts.some((a) => a.email === slot.account));
  return (
    <>
      <MailPromise />
      <Rule />
      <div className={styles.accounts}>
        <AnimatePresence initial={false}>
          {state.accounts.map((account) => (
            <Collapse key={account.email}>
              <GmailAccountBlock
                account={account}
                slot={slot !== null && slot.account === account.email ? slot : null}
                signingIn={signingIn}
              />
            </Collapse>
          ))}
        </AnimatePresence>
      </div>
      <AnimatePresence initial={false}>
        {addSlot ? (
          <Collapse key="signing-in">
            <div className={styles.addSlot}>
              <SlotBody slot={slot} />
            </div>
          </Collapse>
        ) : (
          <Collapse key="add">
            <div className={styles.addSlot}>
              <span className={styles.addAction}>
                <ConnectorAction
                  label={GMAIL.addAccount}
                  ariaLabel={INTEGRATIONS.gmail.addAria}
                  icon={ADD_MARK}
                  disabled={full || signingIn}
                  onClick={() => void startGmailSignIn('connect', null, 'inline')}
                />
              </span>
              {full ? <p className={styles.caption}>{fill(GMAIL.accountsFull, { max: GMAIL_ACCOUNTS_MAX })}</p> : null}
            </div>
          </Collapse>
        )}
      </AnimatePresence>
      <div className={styles.switches}>
        <Rule />
        <SwitchRow
          title={GMAIL.askBeforeWeb}
          note={askWeb ? GMAIL.askBeforeWebOn : GMAIL.askBeforeWebOff}
          warning={!askWeb}
          checked={askWeb}
          disabled={pending !== null || state.status !== 'connected'}
          onChange={(askBeforeWeb) => write({ askBeforeWeb })}
        />
        <Rule />
        <p className={styles.caption}>{storeText(GMAIL.workText)}</p>
      </div>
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
          onClick={() => void startGmailSignIn('connect', null, 'inline')}
        />
      );
    case 'cancel':
      return (
        <ConnectorAction
          label={INTEGRATIONS.cancel}
          ariaLabel={INTEGRATIONS.gmail.cancelAria}
          onClick={() => {
            if (model.signIn !== null) cancelSignIn(model.signIn);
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
          onClick={() => void startGmailSignIn(action.purpose, null, 'inline')}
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
          onToggle={() => {
            // An outcome shown in the details holds them open; closing lets it go.
            if (open) releaseInlineOutcome();
            setOpen(!open);
          }}
        />
      );
    case 'finish-disconnect':
      return (
        <ConnectorAction
          tone="accent"
          label={INTEGRATIONS.retry}
          ariaLabel={INTEGRATIONS.gmail.finishAria}
          onClick={finishDisconnect}
        />
      );
  }
}

/** Finish the Disconnects still pending: the route with no account touches no connected account. */
function finishDisconnect(): void {
  void mutate<GmailState>('POST', '/gmail/disconnect').catch(() => toast.error(GMAIL.disconnectFailed));
}

/** The notice of a Disconnect still pending; while accounts are connected its Retry sits in the notice. */
function gmailNotice(model: GmailRowModel, state: GmailState): ReactNode {
  if (model.notice === undefined) return undefined;
  if (model.action.kind === 'finish-disconnect' || state.accounts.length === 0) return model.notice;
  return (
    <>
      {model.notice}{' '}
      <button
        type="button"
        className={styles.noticeRetry}
        aria-label={INTEGRATIONS.gmail.finishAria}
        onClick={finishDisconnect}
      >
        {INTEGRATIONS.retry}
      </button>
    </>
  );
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

  // A sign-in or its outcome in the details keeps them open, also when it started elsewhere.
  const open = model.details === 'connecting' || (model.details === 'accounts' && (toggled || model.slot !== null));
  const details =
    model.details === 'connecting' && model.signIn !== null ? (
      <GmailConnecting signIn={model.signIn} />
    ) : model.details === 'accounts' ? (
      <GmailAccounts state={state} slot={model.slot} />
    ) : undefined;
  return (
    <ConnectorRow
      name={INTEGRATIONS.gmail.name}
      mark={GMAIL_MARK}
      line={model.line}
      actionKey={model.key}
      action={gmailAction(model, open, detailsId, setToggled)}
      notice={gmailNotice(model, state)}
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
function newest(read: GhAuthAnswer | undefined, rechecked: GhAuthAnswer | null): GhAuthAnswer | undefined {
  if (rechecked === null) return read;
  if (read === undefined) return rechecked;
  return read.checkedAt > rechecked.checkedAt ? read : rechecked;
}

const GITHUB_MARK = <GithubMark size={16} />;

/** Whether Personal reads GitHub. It is chosen on the computer that holds the sign-in: a paired device only sees it. */
function GithubSwitch(props: { checked: boolean; onChanged: (answer: GhAuthAnswer) => void }): ReactElement {
  const isRemote = useRemoteSnapshot()?.isRemoteSession === true;
  const [pending, setPending] = useState<boolean | null>(null);
  const write = (useInPersonal: boolean): void => {
    setPending(useInPersonal);
    mutate<GhAuthAnswer>('PUT', '/github/switches', { useInPersonal }).then(
      (answer) => {
        props.onChanged(answer);
        setPending(null);
      },
      () => {
        toast.error(INTEGRATIONS.github.switchFailed);
        setPending(null);
      },
    );
  };
  return (
    <div className={styles.switches}>
      <SwitchRow
        title={INTEGRATIONS.github.useInPersonal}
        note={INTEGRATIONS.github.useInPersonalNote}
        ariaLabel={INTEGRATIONS.github.useInPersonalAria}
        checked={pending ?? props.checked}
        disabled={isRemote || pending !== null}
        onChange={write}
      />
      {isRemote ? (
        <p className={styles.caption} role="note">
          {INTEGRATIONS.github.hostOnly}
        </p>
      ) : null}
    </div>
  );
}

function GithubRow(): ReactElement {
  const detailsId = useId();
  const auth = useJson<GhAuthAnswer>('/github/auth');
  const [rechecked, setRechecked] = useState<GhAuthAnswer | null>(null);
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
    mutate<GhAuthAnswer>('POST', '/github/auth/recheck').then(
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
        <ConnectorChecks label={INTEGRATIONS.can} checks={[INTEGRATIONS.github.can, INTEGRATIONS.github.canPersonal]} />
        <GithubSwitch checked={state.useInPersonal} onChanged={setRechecked} />
        <p className={styles.caption}>{GH.description}</p>
        <KeyValue layout="rows" ariaLabel={GH.rows.label} items={rowsOf(state)} />
        <ConnectorFoot text={INTEGRATIONS.github.signOut} actions={recheckButton} />
      </>
    );
  } else if (state !== undefined && model.details === 'fix') {
    details = (
      <>
        <Extra extra={githubHead(state).extra} />
        {state.useInPersonal ? <GithubSwitch checked onChanged={setRechecked} /> : null}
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

/** Settings, Integrations: Gmail, the GitHub CLI sign-in, 1Password and iMessage, one row each. */
export function IntegrationsTab(): ReactElement {
  return (
    <div className={settingsStyles.body}>
      <PageSection title={INTEGRATIONS.title} description={storeText(INTEGRATIONS.description)}>
        <ConnectorList
          label={INTEGRATIONS.label}
          footer={
            <>
              <Lock size={14} strokeWidth={1.75} aria-hidden="true" />
              <span>{storeText(INTEGRATIONS.footer)}</span>
            </>
          }
        >
          <GmailRow />
          <GithubRow />
          <OnePasswordRow />
          <IMessageRow />
        </ConnectorList>
      </PageSection>
    </div>
  );
}
