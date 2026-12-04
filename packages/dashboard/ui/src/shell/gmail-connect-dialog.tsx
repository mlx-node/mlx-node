import { Mail, Settings2 } from 'lucide-react';
import { createElement, type ReactElement, useEffect, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';

import { MorphLoader } from '../components/arc-x/morph-loader/morph-loader';
import { Alert } from '../components/arc/alert/alert';
import { Button } from '../components/arc/button/button';
import { CopyButton } from '../components/arc/copy-button/copy-button';
import { Dialog, DialogContent } from '../components/arc/dialog/dialog';
import { fill } from '../lib/chat-strings';
import {
  cancelGmailSignIn,
  observeGmail,
  reopenGmailSignIn,
  startGmailSignIn,
  useGmailConnect,
} from '../lib/gmail-connect';
import { GMAIL } from '../lib/gmail-strings';
import {
  connectTarget,
  dialogShows,
  GMAIL_SETTINGS_PATH,
  gmailPageView,
  outcomeText,
  SHOW_UNVERIFIED_NOTE,
} from '../lib/gmail-view';
import { useChatHost } from '../pages/chat/use-chat-host';
import { type AppCommand, useCommands } from './commands';
import styles from './gmail-connect-dialog.module.css';

/**
 * The "Finish in your browser" dialog of a Gmail sign-in, mounted once in the shell. It follows the live Gmail state:
 * it closes by itself when the sign-in connects, and shows how any other end came out. A sign-in started from the
 * Gmail row of Settings, Integrations shows in that row instead; the success toast comes for both. Also the palette's
 * Gmail rows.
 */
export function GmailConnectDialog(): ReactElement {
  const gmail = useChatHost().state?.gmail ?? null;
  const { flow, origin, reopening, note } = useGmailConnect();
  const navigate = useNavigate();

  useEffect(() => {
    if (gmail !== null) observeGmail(gmail);
  }, [gmail]);

  const view = gmail === null ? null : gmailPageView(gmail);
  const target = gmail === null ? null : connectTarget(gmail);
  const commands = useMemo((): AppCommand[] => {
    if (view === null || view === 'unavailable') return [];
    const list: AppCommand[] = [];
    if (view === 'not-connected' || view === 'access-ended' || view === 'connecting') {
      list.push({
        id: 'gmail:connect',
        label: GMAIL.commandConnect,
        group: GMAIL.commandGroup,
        keywords: ['gmail', 'email', 'mail', 'google', 'sign in'],
        icon: createElement(Mail, { size: 16, strokeWidth: 1.75 }),
        run: () => void startGmailSignIn('connect', target),
      });
    }
    list.push({
      id: 'gmail:settings',
      label: GMAIL.commandSettings,
      group: GMAIL.commandGroup,
      keywords: ['gmail', 'email', 'mail', 'google', 'disconnect'],
      icon: createElement(Settings2, { size: 16, strokeWidth: 1.75 }),
      run: () => void navigate(GMAIL_SETTINGS_PATH),
    });
    return list;
  }, [view, target, navigate]);
  useCommands(commands);

  const open = dialogShows(flow, origin);
  const purpose = flow.phase === 'closed' ? 'connect' : flow.purpose;
  const account = flow.phase === 'closed' ? null : flow.account;
  const asks =
    purpose === 'allow-send'
      ? fill(GMAIL.dialogAllowSend, { email: account ?? '' })
      : account === null
        ? GMAIL.dialogConnect
        : fill(GMAIL.dialogConnectAgain, { email: account });

  let title: string = GMAIL.dialogTitle;
  let body: ReactElement;
  if (flow.phase === 'ended' || flow.phase === 'refused') {
    title =
      purpose === 'allow-send'
        ? GMAIL.outcomeTitleSend
        : account === null && gmail?.status === 'connected'
          ? GMAIL.outcomeTitleAdd
          : GMAIL.outcomeTitle;
    const text = flow.phase === 'ended' ? outcomeText(flow.outcome, account) : flow.message;
    const blocked = flow.phase === 'ended' && flow.outcome === 'blocked';
    body = (
      <div className={styles.body}>
        <p role="status" className={styles.outcome}>
          {text}
        </p>
        <div className={styles.footer}>
          <Button type="button" variant="ghost" onClick={cancelGmailSignIn}>
            {GMAIL.close}
          </Button>
          <Button type="button" variant="primary" onClick={() => void startGmailSignIn(purpose, account)}>
            {blocked ? GMAIL.useAnotherAccount : GMAIL.tryAgain}
          </Button>
        </div>
      </div>
    );
  } else {
    const waiting = flow.phase === 'waiting';
    body = (
      <div className={styles.body}>
        <p className={styles.text}>{asks}</p>
        <p role="status" className={styles.waiting}>
          <MorphLoader size={16} status="loading" />
          <span>{waiting ? GMAIL.dialogWaiting : GMAIL.dialogStarting}</span>
        </p>
        {SHOW_UNVERIFIED_NOTE ? (
          <Alert tone="warning" title={GMAIL.unverifiedTitle}>
            {GMAIL.unverifiedText}
          </Alert>
        ) : null}
        {note !== null ? <p className={styles.note}>{note}</p> : null}
        <div className={styles.footer}>
          <CopyButton value={waiting ? flow.authUrl : ''} label={GMAIL.copyLink} disabled={!waiting} />
          <Button
            type="button"
            variant="secondary"
            disabled={!waiting}
            loading={reopening}
            onClick={() => void reopenGmailSignIn()}
          >
            {GMAIL.openAgain}
          </Button>
          <Button type="button" variant="ghost" onClick={cancelGmailSignIn}>
            {GMAIL.cancel}
          </Button>
        </div>
      </div>
    );
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) cancelGmailSignIn();
      }}
    >
      <DialogContent title={title}>{body}</DialogContent>
    </Dialog>
  );
}
