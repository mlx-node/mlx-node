import { Check, Info, Mail } from 'lucide-react';
import { type ReactElement, useCallback, useEffect, useId, useRef, useState } from 'react';

import { ConfirmPopover } from '../components/arc-x/confirm-popover/confirm-popover';
import { MorphLoader } from '../components/arc-x/morph-loader/morph-loader';
import { Panel } from '../components/arc-x/panel/panel';
import { Placeholder } from '../components/arc-x/placeholder/placeholder';
import { Rule } from '../components/arc-x/rule/rule';
import { Alert } from '../components/arc/alert/alert';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import { Switch } from '../components/arc/switch/switch';
import { mutate } from '../lib/api';
import { fill } from '../lib/chat-strings';
import { formatRelativeTime } from '../lib/format';
import { startGmailSignIn } from '../lib/gmail-connect';
import { GMAIL } from '../lib/gmail-strings';
import type { GmailState, GmailSwitchesInput } from '../lib/gmail-types';
import { accountInitial, type GmailPageView, gmailPageView, storeText } from '../lib/gmail-view';
import { toast } from '../lib/toast';
import { useJson } from '../lib/use-api';
import { Page, PageHeader } from '../shell/page';
import { useChatHost } from './chat/use-chat-host';
import styles from './gmail.module.css';

function LoadingPanels(): ReactElement {
  return (
    <div role="status" aria-busy="true" className="grid gap-4">
      <span className="sr-only">{GMAIL.loading}</span>
      <Placeholder height={176} radius="panel" />
      <Placeholder height={64} radius="panel" />
    </div>
  );
}

/** One switch row: its title and note on the left, the switch on the right. */
function SwitchRow(props: {
  title: string;
  note: string;
  checked: boolean;
  disabled: boolean;
  onChange: (value: boolean) => void;
}): ReactElement {
  const titleId = useId();
  const noteId = useId();
  return (
    <div className="flex items-center justify-between gap-4">
      <div className="grid min-w-0 gap-0.5">
        <span id={titleId} className="text-body font-medium text-foreground">
          {props.title}
        </span>
        <span id={noteId} className="text-caption text-secondary">
          {props.note}
        </span>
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

function StatusBadge({ view }: { view: GmailPageView }): ReactElement {
  if (view === 'keychain-error')
    return (
      <Badge tone="danger" dot>
        {storeText(GMAIL.endKeychain)}
      </Badge>
    );
  if (view === 'no-read')
    return (
      <Badge tone="warning" dot>
        {GMAIL.endNoRead}
      </Badge>
    );
  return (
    <Badge tone="success" dot>
      {GMAIL.connected}
    </Badge>
  );
}

/** The connected account: who, when Google last answered, what it may do, the two switches, Disconnect. */
function AccountCard({ state, view }: { state: GmailState; view: GmailPageView }): ReactElement {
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
  const checked =
    state.checkedAt === null ? GMAIL.notChecked : fill(GMAIL.checked, { when: formatRelativeTime(state.checkedAt) });

  return (
    <Panel ariaLabel={email}>
      <div className="grid gap-4">
        <div className="flex min-w-0 items-center gap-3">
          <span aria-hidden="true" className={styles.avatar}>
            {accountInitial(state.email)}
          </span>
          <div className="grid min-w-0 gap-0.5">
            <h3 className="m-0 truncate text-strong font-medium text-foreground" title={email}>
              {email}
            </h3>
            <span className="text-caption text-secondary">{checked}</span>
          </div>
          <span className="ms-auto shrink-0">
            <StatusBadge view={view} />
          </span>
        </div>
        {state.canRead || state.canSend ? (
          <div className="flex flex-wrap gap-2">
            {state.canRead ? (
              <Badge size="sm" outline icon={<Check size={12} aria-hidden="true" />}>
                {GMAIL.chipRead}
              </Badge>
            ) : null}
            {state.canSend ? (
              <Badge size="sm" outline icon={<Check size={12} aria-hidden="true" />}>
                {GMAIL.chipSend}
              </Badge>
            ) : null}
          </div>
        ) : null}
        {view === 'read-only' ? (
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
            <div className="grid gap-0.5">
              <span className="text-body font-medium text-foreground">{GMAIL.readOnlyTitle}</span>
              <span className="text-caption text-secondary">{GMAIL.readOnlyText}</span>
            </div>
            <Button type="button" variant="secondary" size="sm" onClick={() => void startGmailSignIn('allow-send')}>
              {GMAIL.allowSending}
            </Button>
          </div>
        ) : null}
        <Rule />
        <div className="grid gap-3">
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
          <p className="m-0 flex items-start gap-1.5 text-caption text-secondary">
            <Info size={12} aria-hidden="true" className="mt-0.5 shrink-0" />
            <span>{storeText(GMAIL.workNotice)}</span>
          </p>
        </div>
        <Rule />
        <div>
          <ConfirmPopover
            trigger={{ kind: 'button', label: GMAIL.disconnect, size: 'sm', variant: 'ghost' }}
            title={fill(GMAIL.disconnectTitle, { email })}
            description={storeText(GMAIL.disconnectText)}
            confirmLabel={GMAIL.disconnect}
            workingLabel={GMAIL.disconnecting}
            successLabel={GMAIL.disconnected}
            tone="danger"
            align="start"
            onConfirm={async () => {
              try {
                await mutate<GmailState>('POST', '/gmail/disconnect');
              } catch {
                throw new Error(GMAIL.disconnectFailed);
              }
            }}
          />
        </div>
      </div>
    </Panel>
  );
}

/** What it can do, beside Connect, while no account is connected. */
function ConnectPanel(): ReactElement {
  return (
    <Panel ariaLabel={GMAIL.emptyTitle}>
      <EmptyState
        icon={<Mail width={24} height={24} strokeWidth={1.5} />}
        title={GMAIL.emptyTitle}
        description={GMAIL.emptyText}
        action={
          <div className="grid justify-items-center gap-3">
            <ul className="m-0 grid list-none gap-1 p-0 text-body text-secondary">
              {[GMAIL.canSearch, GMAIL.canRead, GMAIL.canDraft].map((line) => (
                <li key={line} className="flex items-center gap-2">
                  <Check size={14} aria-hidden="true" className="shrink-0 text-success" />
                  <span>{line}</span>
                </li>
              ))}
            </ul>
            <Button type="button" variant="primary" onClick={() => void startGmailSignIn('connect')}>
              {GMAIL.connect}
            </Button>
          </div>
        }
      />
    </Panel>
  );
}

/** A sign-in is open in the browser: the dialog may be closed (another window started it, or the page reloaded). */
function ConnectingPanel(): ReactElement {
  return (
    <Panel ariaLabel={GMAIL.connectingTitle}>
      <div className="grid gap-3">
        <p role="status" className="m-0 flex items-center gap-2 text-strong font-medium text-foreground">
          <MorphLoader size={16} status="loading" />
          <span>{GMAIL.connectingTitle}</span>
        </p>
        <p className="m-0 text-body text-secondary">{GMAIL.connectingText}</p>
        <div className="flex flex-wrap gap-2">
          <Button type="button" variant="secondary" size="sm" onClick={() => void startGmailSignIn('connect')}>
            {GMAIL.openAgain}
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => void mutate('POST', '/gmail/connect/cancel').catch(() => {})}
          >
            {GMAIL.cancel}
          </Button>
        </div>
      </div>
    </Panel>
  );
}

function Body({ state }: { state: GmailState }): ReactElement {
  const view = gmailPageView(state);
  if (view === 'unavailable')
    return (
      <Panel ariaLabel={GMAIL.unavailableTitle}>
        <EmptyState
          icon={<Mail width={24} height={24} strokeWidth={1.5} />}
          title={GMAIL.unavailableTitle}
          description={GMAIL.unavailableText}
        />
      </Panel>
    );
  const account = view === 'connected' || view === 'read-only' || view === 'no-read' || view === 'keychain-error';
  return (
    <>
      {view === 'access-ended' ? (
        <Alert tone="warning" title={GMAIL.endedTitle}>
          <span className="grid justify-items-start gap-2">
            <span>{GMAIL.endedText}</span>
            <Button type="button" variant="secondary" size="sm" onClick={() => void startGmailSignIn('connect')}>
              {GMAIL.connectAgain}
            </Button>
          </span>
        </Alert>
      ) : null}
      {view === 'keychain-error' ? (
        <Alert tone="danger" title={storeText(GMAIL.keychainTitle)}>
          {GMAIL.keychainText}
        </Alert>
      ) : null}
      {view === 'no-read' ? (
        <Alert tone="warning" title={GMAIL.noReadTitle}>
          <span className="grid justify-items-start gap-2">
            <span>{GMAIL.noReadText}</span>
            <Button type="button" variant="secondary" size="sm" onClick={() => void startGmailSignIn('connect', true)}>
              {GMAIL.connectAgain}
            </Button>
          </span>
        </Alert>
      ) : null}
      {view === 'not-connected' ? <ConnectPanel /> : null}
      {view === 'connecting' ? <ConnectingPanel /> : null}
      {account ? <AccountCard state={state} view={view} /> : null}
      <Alert tone="info" title={GMAIL.leavesTitle}>
        {GMAIL.leavesText}
      </Alert>
      {!account ? (
        <p className="m-0 flex items-start gap-1.5 text-caption text-secondary">
          <Info size={12} aria-hidden="true" className="mt-0.5 shrink-0" />
          <span>{storeText(GMAIL.workNotice)}</span>
        </p>
      ) : null}
    </>
  );
}

export default function Gmail(): ReactElement {
  const fetched = useJson<GmailState>('/gmail');
  const { reload } = fetched;
  // The host pushes every change; the read covers the time before its first state, and reads the Keychain again.
  const live = useChatHost().state?.gmail;
  const state = live ?? fetched.data;

  const onFocus = useCallback((): void => reload(), [reload]);
  useEffect(() => {
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, [onFocus]);

  return (
    <Page width="reading" busy={fetched.refreshing}>
      <PageHeader title={GMAIL.nav} description={storeText(GMAIL.description)} />
      {state === undefined ? (
        fetched.error !== undefined ? (
          <Alert tone="warning" title={GMAIL.loadError}>
            <span className="grid justify-items-start gap-2">
              <Button type="button" variant="secondary" size="sm" onClick={reload}>
                {GMAIL.tryAgain}
              </Button>
            </span>
          </Alert>
        ) : (
          <LoadingPanels />
        )
      ) : (
        <Body state={state} />
      )}
    </Page>
  );
}
