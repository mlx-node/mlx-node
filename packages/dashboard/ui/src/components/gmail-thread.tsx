import { Mail, MailOpen, PenLine, Search } from 'lucide-react';
import {
  createContext,
  type ReactElement,
  type ReactNode,
  use,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useReducer,
  useRef,
  useState,
} from 'react';

import { getJson, mutate } from '../lib/api';
import { CHAT, fill } from '../lib/chat-strings';
import { formatClock } from '../lib/format';
import { startGmailSignIn } from '../lib/gmail-connect';
import type { GmailResult, GmailSearchItem } from '../lib/gmail-result-text';
import { GMAIL } from '../lib/gmail-strings';
import {
  type DraftBlock,
  type DraftFailure,
  doneFields,
  DRAFT_START,
  draftBlock,
  draftFailureOf,
  type DraftPhase,
  draftStep,
  failureNeedsRecords,
  fromChoices,
  type GmailCall,
  type GmailDraftFields,
  type GmailDraftOf,
  gmailMessageUrl,
  gmailSentUrl,
  sendBody,
  senderName,
  UNDO_MS,
} from '../lib/gmail-tools';
import type { GmailDraftRecord, GmailDraftReopenReply, GmailDraftReply, GmailDraftsResponse } from '../lib/gmail-types';
import { GMAIL_SETTINGS_PATH, storeText } from '../lib/gmail-view';
import type { TranscriptEntry } from '../lib/types';
import { useChatHost } from '../pages/chat/use-chat-host';
import { ButtonLink } from './arc-x/button-link/button-link';
import { CodePanel } from './arc-x/code-panel/code-panel';
import { CompactField } from './arc-x/compact-field/compact-field';
import { InteractionCard } from './arc-x/interaction-card/interaction-card';
import { KeyValue, type KeyValueItem } from './arc-x/key-value/key-value';
import { MorphLoader } from './arc-x/morph-loader/morph-loader';
import { ToolCall, type ToolStatus } from './arc-x/tool-call/tool-call';
import { Badge } from './arc/badge/badge';
import { Button } from './arc/button/button';
import { Select } from './arc/select/select';
import styles from './gmail-thread.module.css';
import { SendCountdown } from './send-countdown';
import { BlockedText, durationOf, toolStatus } from './tool-rows';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function countText(n: number, many: string, one: string, none?: string): string {
  if (n === 0 && none !== undefined) return none;
  return n === 1 ? one : fill(many, { n });
}

function MailList({ items }: { items: readonly GmailSearchItem[] }): ReactElement {
  return (
    <ul className={styles.mailList}>
      {items.map((item) => (
        <li key={item.id} className={styles.mail} data-account={item.account === null ? undefined : ''}>
          <span className={styles.sender} data-unread={item.unread ? '' : undefined} title={item.from}>
            {item.unread ? <span className="sr-only">{GMAIL.unread}, </span> : null}
            {senderName(item.from)}
          </span>
          <span className={styles.subjectText} title={item.subject}>
            {item.subject === '' ? GMAIL.noSubject : item.subject}
          </span>
          {item.account === null ? null : (
            <span className={styles.account} title={item.account}>
              {item.account}
            </span>
          )}
          <span className={styles.date}>{item.date}</span>
        </li>
      ))}
    </ul>
  );
}

function SearchBody({ result }: { result: Extract<GmailResult, { kind: 'search' }> }): ReactElement {
  const missed = result.unsearched.map((u) => u.account);
  return (
    <div className="grid gap-2">
      {missed.length > 0 ? (
        <p className="m-0 text-caption text-secondary">{fill(GMAIL.unsearched, { accounts: missed.join(', ') })}</p>
      ) : null}
      {result.results.length > 0 ? <MailList items={result.results} /> : null}
    </div>
  );
}

function ThreadBody({ result }: { result: Extract<GmailResult, { kind: 'thread' }> }): ReactElement {
  return (
    <div className="grid gap-3">
      {result.account === null ? null : (
        <p className="m-0 text-caption text-secondary">{fill(GMAIL.inAccount, { account: result.account })}</p>
      )}
      {result.cut ? <p className="m-0 text-caption text-secondary">{GMAIL.cutNote}</p> : null}
      {result.messages.map((message) => (
        <div key={message.id} className="grid gap-1">
          <p className="m-0 flex flex-wrap items-baseline justify-between gap-x-3 text-caption">
            <span className="font-medium text-foreground" title={message.from}>
              {senderName(message.from)}
            </span>
            <span className="text-secondary">{message.date}</span>
          </p>
          {message.attachments.length > 0 ? (
            <p className="m-0 text-caption text-secondary">
              {fill(GMAIL.attachments, { names: message.attachments.map((a) => a.name).join(', ') })}
            </p>
          ) : null}
          <CodePanel code={message.text} label={senderName(message.from)} maxLines={8} wrap />
        </div>
      ))}
    </div>
  );
}

function ErrorBody({ code }: { code: Extract<GmailResult, { kind: 'error' }>['code'] }): ReactElement {
  return (
    <div className="grid gap-2">
      <p className="m-0 text-body text-secondary">{GMAIL.errors[code]}</p>
      {code === 'needs-token' ? (
        <span>
          <ButtonLink to={GMAIL_SETTINGS_PATH} size="sm" variant="ghost">
            {GMAIL.settings}
          </ButtonLink>
        </span>
      ) : null}
    </div>
  );
}

function DraftBody({ draft, from }: { draft: GmailDraftFields; from: string | null }): ReactElement {
  const items: KeyValueItem[] = [];
  if (from !== null) items.push({ key: 'from', label: GMAIL.from, value: from });
  items.push({ key: 'to', label: GMAIL.to, value: draft.to });
  if (draft.cc.trim() !== '') items.push({ key: 'cc', label: GMAIL.cc, value: draft.cc });
  items.push({
    key: 'subject',
    label: GMAIL.subject,
    value: draft.subject === '' ? GMAIL.noSubject : draft.subject,
  });
  return (
    <div className="grid gap-2">
      <KeyValue layout="rows" items={items} />
      {draft.body !== '' ? <CodePanel code={draft.body} label={GMAIL.body} maxLines={8} wrap /> : null}
    </div>
  );
}

/** A Gmail search, read or draft as an activity row, like a web search: "Searched Gmail · words · 9 emails". */
export function GmailActivityRow(props: {
  entry: ToolEntry;
  call: GmailCall;
  result: GmailResult | null;
  live: boolean;
}): ReactElement {
  const { entry, call, result } = props;
  const mapped = toolStatus(entry.status);
  const words =
    call.kind === 'search'
      ? { running: GMAIL.searching, done: GMAIL.searched, failed: GMAIL.searchFailed }
      : call.kind === 'read'
        ? { running: GMAIL.reading, done: GMAIL.read, failed: GMAIL.readFailed }
        : {
            running: GMAIL.drafting,
            done: call.draft.threadId !== null ? GMAIL.draftReply : GMAIL.draftNew,
            failed: GMAIL.draftFailed,
          };
  const icon =
    call.kind === 'search' ? (
      <Search size={14} strokeWidth={1.75} />
    ) : call.kind === 'read' ? (
      <MailOpen size={14} strokeWidth={1.75} />
    ) : (
      <PenLine size={14} strokeWidth={1.75} />
    );
  let title =
    call.kind === 'search'
      ? call.query
      : call.kind === 'read'
        ? GMAIL.threadFallback
        : call.draft.subject === ''
          ? GMAIL.noSubject
          : call.draft.subject;
  let status: ToolStatus = mapped.status;
  let statusText: string | undefined;
  let name: string = words.done;
  let detail: string | undefined;
  let body: ReactNode = undefined;
  if (result?.kind === 'thread' && result.subject !== '') title = result.subject;
  if (mapped.status === 'running' || mapped.status === 'pending') {
    if (props.live) {
      name = words.running;
    } else {
      status = 'other';
      statusText = 'not finished';
    }
  } else if (entry.blocked !== undefined) {
    status = 'failed';
    name = CHAT.hook.blockedWord;
    detail = CHAT.hook.blockedBy;
    body = <BlockedText text={entry.blocked} />;
  } else if (result?.kind === 'error') {
    status = 'failed';
    name = words.failed;
    detail = GMAIL.errors[result.code];
    body = <ErrorBody code={result.code} />;
  } else if (mapped.status === 'failed' || mapped.status === 'other' || (result === null && entry.truncated !== true)) {
    status = 'failed';
    name = words.failed;
    detail = GMAIL.callFailed;
    if (entry.output !== undefined && entry.output !== '')
      body = <CodePanel code={entry.output} label={name} maxLines={8} wrap />;
  } else if (result === null) {
    if (entry.output !== undefined && entry.output !== '')
      body = <CodePanel code={entry.output} label={name} maxLines={8} wrap />;
  } else if (result.kind === 'search') {
    detail = countText(result.results.length, GMAIL.emails, GMAIL.oneEmail, GMAIL.noEmails);
    if (result.results.length > 0 || result.unsearched.length > 0) body = <SearchBody result={result} />;
  } else if (result.kind === 'thread') {
    detail =
      result.messages.length < result.total
        ? fill(GMAIL.messagesShown, { shown: result.messages.length, n: result.total })
        : countText(result.total, GMAIL.messages, GMAIL.oneMessage);
    body = <ThreadBody result={result} />;
  } else if (result.kind === 'draft' && call.kind === 'draft') {
    detail = call.draft.to.trim() !== '' ? call.draft.to : undefined;
    body = <DraftBody draft={call.draft} from={result.from} />;
  }
  return (
    <ToolCall
      name={name}
      nameStyle="word"
      icon={icon}
      title={title}
      status={status}
      statusText={statusText}
      detail={detail}
      durationMs={status === 'running' || status === 'pending' ? null : durationOf(entry)}
      ts={entry.ts}
      body={body}
      truncated={entry.truncated}
      defaultOpen={false}
      live={props.live && status === 'running'}
    />
  );
}

// ── draft records of the open conversation ─────────────────────────────────────────────────────────────────────

export interface ThreadDrafts {
  conversationId: string | null;
  /** By tool call id; null before the first read. */
  records: Readonly<Record<string, GmailDraftRecord>> | null;
  /** The host cannot read the records (`drafts-unreadable`): no draft of this conversation can be sent from here. */
  unreadable: boolean;
  put: (callId: string, record: GmailDraftRecord) => void;
  /** The record of a call is gone (Mark as not sent): the draft is open again. */
  drop: (callId: string) => void;
  reload: () => void;
}

const NO_DRAFTS: ThreadDrafts = {
  conversationId: null,
  records: null,
  unreadable: false,
  put: () => {},
  drop: () => {},
  reload: () => {},
};

export const GmailDraftsContext = createContext<ThreadDrafts>(NO_DRAFTS);

/**
 * The draft records of a conversation, read once it shows a draft card, again on `reload`, and again when a Send of
 * any window ends (`sendsEnded`, pushed with the host state), so a draft read as `sending` shows how it ended.
 */
export function useThreadDrafts(conversationId: string | null, hasDraft: boolean): ThreadDrafts {
  const [records, setRecords] = useState<{
    id: string;
    drafts: Record<string, GmailDraftRecord>;
    unreadable?: true;
  } | null>(null);
  const [nonce, setNonce] = useState(0);
  const sendsEnded = useChatHost().state?.gmail.sendsEnded ?? 0;
  const want = hasDraft && conversationId !== null ? conversationId : null;

  useEffect(() => {
    if (want === null) return;
    let live = true;
    getJson<GmailDraftsResponse>(`/gmail/conversations/${encodeURIComponent(want)}/drafts`).then(
      (reply) => {
        if (live) setRecords({ id: want, drafts: reply.drafts });
      },
      (error: unknown) => {
        if (!live) return;
        if (draftFailureOf(error) === 'drafts-unreadable') setRecords({ id: want, drafts: {}, unreadable: true });
        else setRecords((was) => (was?.id === want ? was : { id: want, drafts: {} }));
      },
    );
    return () => {
      live = false;
    };
  }, [want, nonce, sendsEnded]);

  const put = useCallback(
    (callId: string, record: GmailDraftRecord): void => {
      if (conversationId === null) return;
      setRecords((was) => ({
        id: conversationId,
        drafts: { ...(was?.id === conversationId ? was.drafts : {}), [callId]: record },
      }));
    },
    [conversationId],
  );
  const drop = useCallback(
    (callId: string): void => {
      if (conversationId === null) return;
      setRecords((was) => {
        if (was?.id !== conversationId || !(callId in was.drafts)) return was;
        const drafts = { ...was.drafts };
        delete drafts[callId];
        return { id: conversationId, drafts };
      });
    },
    [conversationId],
  );
  const reload = useCallback((): void => setNonce((n) => n + 1), []);
  const mine = records !== null && records.id === conversationId ? records : null;
  const shown = mine?.drafts ?? null;
  const unreadable = mine?.unreadable === true;
  return useMemo(
    () => ({ conversationId, records: shown, unreadable, put, drop, reload }),
    [conversationId, shown, unreadable, put, drop, reload],
  );
}

// ── the draft card ─────────────────────────────────────────────────────────────────────────────────────────────

/** The account a sent or unknown record went out from; null for any other record. */
function recordAccount(record: GmailDraftRecord): string | null {
  return record.state === 'sent' || record.state === 'unknown' ? record.account : null;
}

function blockText(block: DraftBlock): string {
  switch (block.kind) {
    case 'unavailable':
      return GMAIL.draftUnavailable;
    case 'not-connected':
      return block.account === null ? GMAIL.draftNotConnected : fill(GMAIL.draftAccountGone, { email: block.account });
    case 'ended':
      return fill(GMAIL.draftEnded, { email: block.account });
    case 'keychain':
      return storeText(GMAIL.draftKeychain);
    case 'read-only':
      return fill(GMAIL.draftReadOnly, { email: block.account });
  }
}

function failureText(failure: DraftFailure): string {
  return fill(GMAIL.notSent, { reason: storeText(GMAIL.sendReasons[failure]) });
}

function StaticDraft(props: { fields: GmailDraftFields; from: string | null; discarded: boolean }): ReactElement {
  const { fields, from, discarded } = props;
  const rows: Array<[string, string]> = [];
  if (from !== null) rows.push([GMAIL.from, from]);
  rows.push([GMAIL.to, fields.to]);
  if (fields.cc.trim() !== '') rows.push([GMAIL.cc, fields.cc]);
  rows.push([GMAIL.subject, fields.subject]);
  return (
    <div className={styles.static} data-discarded={discarded ? '' : undefined}>
      {rows.map(([label, value]) => (
        <div key={label} className={styles.staticRow}>
          <span className={styles.staticLabel}>{label}</span>
          <span className={styles.staticValue}>{value}</span>
        </div>
      ))}
      <p className={styles.staticBody}>{fields.body}</p>
    </div>
  );
}

/**
 * The card of one `gmail_draft` call: the person may change every field, then Send. Send waits 5 s with Undo before
 * it calls the send route, so a card that is gone before then (the window closed, the conversation changed) sends
 * nothing and the draft stays. The record of a sent or discarded draft comes back with the drafts route.
 */
export function GmailDraftCard({ entry, draft }: { entry: ToolEntry; draft: GmailDraftOf }): ReactElement {
  const drafts = use(GmailDraftsContext);
  const record = drafts.records?.[entry.id];
  const gmail = useChatHost().state?.gmail ?? null;
  const [fields, setFields] = useState<GmailDraftFields>(draft.fields);
  // The From the person picked when the host left it open (several accounts on, a new mail with no `from`).
  const [picked, setPicked] = useState<string | null>(null);
  const choices = fromChoices(gmail);
  const account = draft.from ?? picked ?? (choices.length === 1 ? choices[0]! : null);
  const [phase, dispatch] = useReducer(draftStep, DRAFT_START);
  const [failedOn, setFailedOn] = useState<'send' | 'discard'>('send');
  const [reopenFailed, setReopenFailed] = useState(false);
  const [status, setStatus] = useState('');
  const ran = useRef<DraftPhase | null>(null);
  const bodyId = useId();
  const { conversationId, put, drop, reload } = drafts;

  const loaded = drafts.records !== null;
  useEffect(() => {
    if (record !== undefined && (phase.kind !== 'done' || phase.record !== record))
      dispatch({ type: 'record', record });
    // The Send it read as `sending` ended with no record: Gmail refused it, and the draft is open again.
    else if (record === undefined && loaded) dispatch({ type: 'cleared' });
  }, [record, phase, loaded]);

  useEffect(() => {
    if (ran.current === phase || conversationId === null) return;
    if (phase.kind !== 'sending' && phase.kind !== 'discarding' && phase.kind !== 'reopening') return;
    ran.current = phase;
    const base = `/gmail/conversations/${encodeURIComponent(conversationId)}/drafts/${encodeURIComponent(entry.id)}`;
    if (phase.kind === 'reopening') {
      setReopenFailed(false);
      mutate<GmailDraftReopenReply>('POST', `${base}/not-sent`).then(
        () => {
          // What was tried is what the person edits next.
          setFields((was) => doneFields(was, phase.record));
          if (phase.record.state === 'unknown') setPicked(phase.record.account);
          drop(entry.id);
          dispatch({ type: 'reopened' });
          setStatus(GMAIL.reopenedStatus);
        },
        (error: unknown) => {
          dispatch({ type: 'failed', failure: draftFailureOf(error) });
          setReopenFailed(true);
          reload();
        },
      );
      return;
    }
    if (phase.kind === 'sending' && account === null) {
      setFailedOn('send');
      dispatch({ type: 'failed', failure: 'failed' });
      return;
    }
    const request =
      phase.kind === 'sending' && account !== null
        ? mutate<GmailDraftReply>('POST', `${base}/send`, sendBody(account, fields))
        : mutate<GmailDraftReply>('POST', `${base}/discard`);
    request.then(
      (reply) => {
        put(entry.id, reply.draft);
        dispatch({ type: 'record', record: reply.draft });
        if (reply.draft.state === 'sent') setStatus(fill(GMAIL.sentStatus, { to: reply.draft.to }));
      },
      (error: unknown) => {
        const failure = draftFailureOf(error);
        setFailedOn(phase.kind === 'sending' ? 'send' : 'discard');
        dispatch({ type: 'failed', failure });
        if (failureNeedsRecords(failure)) reload();
      },
    );
  }, [phase, conversationId, entry.id, fields, account, put, drop, reload]);

  const block = draftBlock(gmail, account);
  const reply = draft.fields.threadId !== null;
  const title = reply ? GMAIL.draftReply : GMAIL.draftNew;
  const icon = <Mail size={14} strokeWidth={1.75} />;

  // The Send may have reached Gmail: never Send again from here, only Check in Gmail or Mark as not sent.
  const unknown =
    phase.kind === 'reopening'
      ? phase.record
      : phase.kind === 'done' && phase.record.state === 'unknown'
        ? phase.record
        : phase.kind === 'editing' && phase.failure === 'delivery-unknown'
          ? null
          : undefined;
  if (unknown !== undefined) {
    const reopening = phase.kind === 'reopening';
    return (
      <InteractionCard
        icon={icon}
        title={title}
        meta={
          <Badge size="sm" tone="warning" dot>
            {GMAIL.badgeUnknown}
          </Badge>
        }
        warnings={[GMAIL.unknownLine, ...(reopenFailed ? [GMAIL.markNotSentFailed] : [])]}
        actions={
          <>
            <a
              className="link text-caption"
              href={gmailSentUrl(unknown === null ? account : recordAccount(unknown))}
              target="_blank"
              rel="noreferrer"
            >
              {GMAIL.checkInGmail}
            </a>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              loading={reopening}
              disabled={reopening || unknown === null || conversationId === null}
              onClick={() => dispatch({ type: 'reopen' })}
            >
              {GMAIL.markNotSent}
            </Button>
          </>
        }
        busy={reopening}
      >
        <StaticDraft
          fields={unknown === null ? fields : doneFields(fields, unknown)}
          from={unknown === null ? account : recordAccount(unknown)}
          discarded={false}
        />
        <span role="status" className="sr-only">
          {status}
        </span>
      </InteractionCard>
    );
  }

  if (phase.kind === 'done' && phase.record.state === 'sending') {
    return (
      <InteractionCard
        icon={icon}
        title={title}
        meta={
          <Badge size="sm" tone="warning" dot>
            {GMAIL.badgeSending}
          </Badge>
        }
        actions={
          <span className="inline-flex items-center gap-2 text-caption text-foreground">
            <MorphLoader size={14} status="loading" />
            {GMAIL.sendingNow}
          </span>
        }
        busy
      >
        <StaticDraft fields={fields} from={account} discarded={false} />
      </InteractionCard>
    );
  }

  if (phase.kind === 'done') {
    const done = phase.record;
    const sent = done.state === 'sent';
    return (
      <InteractionCard
        icon={icon}
        title={title}
        meta={
          sent ? (
            <Badge size="sm" tone="success" dot>
              {GMAIL.badgeSent}
            </Badge>
          ) : (
            <Badge size="sm" outline>
              {GMAIL.badgeDiscarded}
            </Badge>
          )
        }
        actions={
          sent ? (
            <p className="m-0 text-caption text-secondary">
              {fill(GMAIL.sentLine, { to: done.to, time: formatClock(done.at) })}
              {' · '}
              <a className="link" href={gmailMessageUrl(done.messageId, done.account)} target="_blank" rel="noreferrer">
                {GMAIL.openInGmail}
              </a>
            </p>
          ) : (
            <p className="m-0 text-caption text-secondary">{GMAIL.discardedLine}</p>
          )
        }
      >
        <StaticDraft fields={doneFields(fields, done)} from={recordAccount(done) ?? account} discarded={!sent} />
        <span role="status" className="sr-only">
          {status}
        </span>
      </InteractionCard>
    );
  }

  const counting = phase.kind === 'counting';
  const busy = counting || phase.kind === 'sending' || phase.kind === 'discarding';
  const warnings: string[] = [];
  if (block !== null) warnings.push(blockText(block));
  if (drafts.unreadable) warnings.push(GMAIL.draftRecordsUnreadable);
  if (phase.kind === 'editing' && phase.failure !== null) {
    const shown = failedOn === 'send' ? failureText(phase.failure) : GMAIL.discardFailed;
    const said =
      (block?.kind === 'read-only' && phase.failure === 'read-only') ||
      (drafts.unreadable && phase.failure === 'drafts-unreadable');
    if (!said) warnings.push(shown);
  }
  const noTo = fields.to.trim() === '';
  const noFrom = account === null && choices.length > 1;

  const edit = (change: Partial<GmailDraftFields>): void => setFields((was) => ({ ...was, ...change }));
  const send = (): void => {
    setStatus(fill(GMAIL.sendingIn, { n: UNDO_MS / 1000 }));
    dispatch({ type: 'send', now: Date.now() });
  };

  let actions: ReactNode;
  if (counting) {
    actions = (
      <SendCountdown
        startedAt={phase.startedAt}
        onDue={(now) => dispatch({ type: 'tick', now })}
        onUndo={() => {
          dispatch({ type: 'undo' });
          setStatus(GMAIL.undoStatus);
        }}
      />
    );
  } else if (phase.kind === 'sending') {
    actions = (
      <span className="inline-flex items-center gap-2 text-caption text-foreground">
        <MorphLoader size={14} status="loading" />
        {GMAIL.sendingNow}
      </span>
    );
  } else {
    const blocked = block !== null || drafts.unreadable;
    const primary =
      block?.kind === 'read-only' ? (
        <Button
          type="button"
          variant="primary"
          size="sm"
          onClick={() => void startGmailSignIn('allow-send', block.account)}
        >
          {GMAIL.allowSending}
        </Button>
      ) : block?.kind === 'ended' ? (
        <Button
          type="button"
          variant="primary"
          size="sm"
          onClick={() => void startGmailSignIn('connect', block.account)}
        >
          {GMAIL.connectAgain}
        </Button>
      ) : block?.kind === 'not-connected' ? (
        <Button type="button" variant="primary" size="sm" onClick={() => void startGmailSignIn('connect')}>
          {GMAIL.connect}
        </Button>
      ) : (
        <Button
          type="button"
          variant="primary"
          size="sm"
          disabled={blocked || noTo || noFrom || account === null || conversationId === null}
          onClick={send}
        >
          {phase.kind === 'editing' && phase.failure !== null && failedOn === 'send' ? GMAIL.tryAgain : GMAIL.send}
        </Button>
      );
    actions = (
      <>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          loading={phase.kind === 'discarding'}
          disabled={phase.kind === 'discarding' || conversationId === null || drafts.unreadable}
          onClick={() => dispatch({ type: 'discard' })}
        >
          {GMAIL.discard}
        </Button>
        {primary}
      </>
    );
  }

  const meta = (
    <Badge size="sm" tone="warning" dot>
      {busy && phase.kind !== 'discarding' ? GMAIL.badgeSending : GMAIL.badgeNotSent}
    </Badge>
  );

  return (
    <InteractionCard
      icon={icon}
      title={title}
      meta={meta}
      warnings={warnings}
      actions={actions}
      notes={[noTo && !busy ? GMAIL.needTo : noFrom && !busy ? GMAIL.needFrom : GMAIL.onlyYou]}
      busy={phase.kind === 'sending' || phase.kind === 'discarding'}
    >
      <div className={styles.fields}>
        {draft.from === null && choices.length > 1 ? (
          <div className={styles.from}>
            <span aria-hidden="true">{GMAIL.from}</span>
            <CompactField>
              <Select
                label={GMAIL.from}
                placeholder={GMAIL.fromPlaceholder}
                className={styles.fromTrigger}
                options={(picked === null || choices.includes(picked) ? choices : [...choices, picked]).map(
                  (email) => ({ value: email, label: email }),
                )}
                value={picked ?? ''}
                disabled={busy}
                onValueChange={setPicked}
              />
            </CompactField>
          </div>
        ) : account !== null ? (
          <div className={styles.from}>
            <span>{GMAIL.from}</span>
            <span className={styles.fromValue}>{account}</span>
          </div>
        ) : null}
        <label className={styles.label}>
          {GMAIL.to}
          <input
            className={styles.input}
            type="text"
            value={fields.to}
            readOnly={busy}
            spellCheck={false}
            onChange={(event) => edit({ to: event.target.value })}
          />
        </label>
        <label className={styles.label}>
          {GMAIL.cc}
          <input
            className={styles.input}
            type="text"
            value={fields.cc}
            readOnly={busy}
            spellCheck={false}
            onChange={(event) => edit({ cc: event.target.value })}
          />
        </label>
        <label className={styles.label}>
          {GMAIL.subject}
          <input
            className={styles.input}
            type="text"
            value={fields.subject}
            readOnly={busy}
            onChange={(event) => edit({ subject: event.target.value })}
          />
        </label>
        <label htmlFor={bodyId} className="sr-only">
          {GMAIL.body}
        </label>
        <textarea
          id={bodyId}
          className={styles.body}
          value={fields.body}
          readOnly={busy}
          rows={6}
          onChange={(event) => edit({ body: event.target.value })}
        />
      </div>
      <span role="status" className="sr-only">
        {status}
      </span>
    </InteractionCard>
  );
}
