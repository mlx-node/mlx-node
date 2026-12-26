import { MessageCircle, Paperclip, X } from 'lucide-react';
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
import type {
  IMessageChatListItem,
  IMessageErrorCode,
  IMessageResult,
  IMessageSearchHitItem,
} from '../lib/imessage-result-text';
import { IMESSAGE } from '../lib/imessage-strings';
import {
  IMESSAGE_DRAFT_START,
  IMESSAGE_UNDO_MS,
  type IMessageCall,
  type IMessageDraftFailure,
  type IMessageDraftFields,
  type IMessageDraftPhase,
  imessageDoneFields,
  imessageDraftBlock,
  imessageDraftFailureOf,
  imessageDraftStep,
  imessageFailureNeedsRecords,
  imessageRecipientLabel,
  imessageSendBody,
} from '../lib/imessage-tools';
import type {
  IMessageDraftRecord,
  IMessageDraftReopenReply,
  IMessageDraftReply,
  IMessageDraftsResponse,
  IMessageState,
} from '../lib/imessage-types';
import { IMESSAGE_SETTINGS_PATH } from '../lib/imessage-view';
import { useRemoteSnapshot } from '../lib/remote';
import { toast } from '../lib/toast';
import type { TranscriptEntry } from '../lib/types';
import { useChatHost } from '../pages/chat/use-chat-host';
import { ButtonLink } from './arc-x/button-link/button-link';
import { CodePanel } from './arc-x/code-panel/code-panel';
import { InteractionCard } from './arc-x/interaction-card/interaction-card';
import { KeyValue, type KeyValueItem } from './arc-x/key-value/key-value';
import { MorphLoader } from './arc-x/morph-loader/morph-loader';
import { ToolCall, type ToolStatus } from './arc-x/tool-call/tool-call';
import { Badge } from './arc/badge/badge';
import { Button } from './arc/button/button';
import styles from './imessage-thread.module.css';
import { SendCountdown } from './send-countdown';
import { BlockedText, durationOf, toolStatus } from './tool-rows';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function countText(n: number, many: string, one: string, none?: string): string {
  if (n === 0 && none !== undefined) return none;
  return n === 1 ? one : fill(many, { n });
}

function attachmentBasename(filePath: string): string {
  const slash = Math.max(filePath.lastIndexOf('/'), filePath.lastIndexOf('\\'));
  return slash === -1 ? filePath : filePath.slice(slash + 1);
}

function ChatsBody({ chats }: { chats: readonly IMessageChatListItem[] }): ReactElement {
  return (
    <ul className={styles.list}>
      {chats.map((chat) => (
        <li key={chat.guid} className={styles.listItem}>
          <span className={styles.primary} title={chat.handle || chat.guid}>
            {chat.name || chat.handle || chat.guid}
          </span>
          <span className={styles.secondary} title={chat.preview}>
            {chat.preview}
          </span>
          <span className={styles.date}>{chat.date}</span>
        </li>
      ))}
    </ul>
  );
}

function MessagesBody({ result }: { result: Extract<IMessageResult, { kind: 'messages' }> }): ReactElement {
  return (
    <div className="grid gap-3">
      {result.cut ? <p className="m-0 text-caption text-secondary">{IMESSAGE.cutNote}</p> : null}
      {result.messages.map((message) => {
        const sender = message.me ? IMESSAGE.you : message.from;
        const tags: string[] = [];
        if (message.edited) tags.push(IMESSAGE.edited);
        if (message.retracted) tags.push(IMESSAGE.unsent);
        return (
          <div key={message.id} className="grid gap-1">
            <p className="m-0 flex flex-wrap items-baseline justify-between gap-x-3 text-caption">
              <span className="font-medium text-foreground">
                {sender}
                {tags.length > 0 ? <span className="font-normal text-secondary"> · {tags.join(' · ')}</span> : null}
              </span>
              <span className="text-secondary">{message.date}</span>
            </p>
            {message.attachments.length > 0 ? (
              <p className="m-0 text-caption text-secondary">
                {fill(IMESSAGE.attachments, { names: message.attachments.map((a) => a.name).join(', ') })}
              </p>
            ) : null}
            {message.text !== '' ? <CodePanel code={message.text} label={sender} maxLines={8} wrap /> : null}
          </div>
        );
      })}
    </div>
  );
}

function SearchBody({ hits }: { hits: readonly IMessageSearchHitItem[] }): ReactElement {
  return (
    <ul className={styles.list}>
      {hits.map((hit) => {
        const sender = hit.me ? IMESSAGE.you : hit.from;
        const heading = hit.chatName !== '' && hit.chatName !== sender ? `${hit.chatName} · ${sender}` : sender;
        return (
          <li key={`${hit.chatGuid}:${hit.id}:${hit.n}`} className={styles.listItem}>
            <span className={styles.primary} title={heading}>
              {heading}
            </span>
            <span className={styles.secondary} title={hit.snippet}>
              {hit.snippet}
            </span>
            <span className={styles.date}>{hit.date}</span>
          </li>
        );
      })}
    </ul>
  );
}

function ErrorBody({ code }: { code: IMessageErrorCode }): ReactElement {
  const needsSettings = code === 'needs-permissions' || code === 'no-automation';
  return (
    <div className="grid gap-2">
      <p className="m-0 text-body text-secondary">{IMESSAGE.errors[code]}</p>
      {needsSettings ? (
        <span>
          <ButtonLink to={IMESSAGE_SETTINGS_PATH} size="sm" variant="ghost">
            {IMESSAGE.settings}
          </ButtonLink>
        </span>
      ) : null}
    </div>
  );
}

function ReadOnlyDraftBody(props: {
  fields: {
    target: string;
    recipient: string | null;
    handle: string | null;
    chatGuid: string | null;
    text: string;
    attachmentPath: string | null;
  };
}): ReactElement {
  const { fields } = props;
  const items: KeyValueItem[] = [{ key: 'to', label: IMESSAGE.to, value: imessageRecipientLabel(fields) }];
  if (fields.handle !== null && fields.handle !== fields.recipient) {
    items.push({ key: 'handle', label: IMESSAGE.handle, value: fields.handle });
  }
  if (fields.attachmentPath !== null) {
    items.push({ key: 'attachment', label: IMESSAGE.attachment, value: attachmentBasename(fields.attachmentPath) });
  }
  return (
    <div className="grid gap-2">
      <KeyValue layout="rows" items={items} />
      {fields.text !== '' ? <CodePanel code={fields.text} label={IMESSAGE.message} maxLines={8} wrap /> : null}
    </div>
  );
}

/**
 * An iMessage tool call rendered as a thread activity row (`list_chats`, `get_messages`, `search_messages`,
 * or read-only `send_message`).
 */
export function IMessageActivityRow(props: {
  entry: ToolEntry;
  call: IMessageCall;
  result: IMessageResult | null;
  live: boolean;
}): ReactElement {
  const { entry, call, result } = props;
  const mapped = toolStatus(entry.status);
  const words =
    call.kind === 'list_chats'
      ? { running: IMESSAGE.listingChats, done: IMESSAGE.listedChats, failed: IMESSAGE.listChatsFailed }
      : call.kind === 'get_messages'
        ? { running: IMESSAGE.readingChat, done: IMESSAGE.readChat, failed: IMESSAGE.readChatFailed }
        : call.kind === 'search_messages'
          ? {
              running: IMESSAGE.searchingMessages,
              done: IMESSAGE.searchedMessages,
              failed: IMESSAGE.searchMessagesFailed,
            }
          : { running: IMESSAGE.draftingMessage, done: IMESSAGE.draftedMessage, failed: IMESSAGE.draftMessageFailed };

  const icon = <MessageCircle size={14} strokeWidth={1.75} />;

  let title: string | undefined;
  if (call.kind === 'list_chats') {
    title = call.query ?? undefined;
  } else if (call.kind === 'get_messages') {
    title = result?.kind === 'messages' && result.chatName !== '' ? result.chatName : call.chatId;
  } else if (call.kind === 'search_messages') {
    title = call.query;
  } else {
    title =
      result?.kind === 'draft'
        ? imessageRecipientLabel({
            recipient: result.draft.recipient,
            handle: result.draft.handle,
            target: result.draft.target,
          })
        : call.draft.target;
  }

  let status: ToolStatus = mapped.status;
  let statusText: string | undefined;
  let name: string = words.done;
  let detail: string | undefined;
  let body: ReactNode = undefined;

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
    detail = IMESSAGE.errors[result.code];
    body = <ErrorBody code={result.code} />;
  } else if (mapped.status === 'failed' || mapped.status === 'other' || (result === null && entry.truncated !== true)) {
    status = 'failed';
    name = words.failed;
    detail = IMESSAGE.callFailed;
    if (entry.output !== undefined && entry.output !== '') {
      body = <CodePanel code={entry.output} label={name} maxLines={8} wrap />;
    }
  } else if (result === null) {
    if (entry.output !== undefined && entry.output !== '') {
      body = <CodePanel code={entry.output} label={name} maxLines={8} wrap />;
    }
  } else if (result.kind === 'chats') {
    detail = countText(result.chats.length, IMESSAGE.chatsCount, IMESSAGE.oneChat, IMESSAGE.noChats);
    if (result.chats.length > 0) body = <ChatsBody chats={result.chats} />;
  } else if (result.kind === 'messages') {
    detail =
      result.messages.length < result.total
        ? fill(IMESSAGE.messagesShown, { shown: result.messages.length, n: result.total })
        : countText(result.total, IMESSAGE.messagesCount, IMESSAGE.oneMessage, IMESSAGE.noMessages);
    if (result.messages.length > 0 || result.cut) body = <MessagesBody result={result} />;
  } else if (result.kind === 'search') {
    detail = countText(result.hits.length, IMESSAGE.hitsCount, IMESSAGE.oneHit, IMESSAGE.noHits);
    if (result.hits.length > 0) body = <SearchBody hits={result.hits} />;
  } else if (result.kind === 'draft' && call.kind === 'send_message') {
    detail =
      result.draft.handle !== null && result.draft.handle !== title
        ? result.draft.handle
        : result.draft.attachment !== null
          ? attachmentBasename(result.draft.attachment)
          : undefined;
    body = (
      <ReadOnlyDraftBody
        fields={{
          target: result.draft.target,
          recipient: result.draft.recipient,
          handle: result.draft.handle,
          chatGuid: result.draft.chatGuid,
          text: call.draft.text,
          attachmentPath: result.draft.attachment,
        }}
      />
    );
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

// ── iMessage draft records of the open conversation ─────────────────────────────────────────────────────────────

export interface IMessageThreadDrafts {
  conversationId: string | null;
  /** By tool call id; null before the first read. */
  records: Readonly<Record<string, IMessageDraftRecord>> | null;
  /** The host cannot read the records (`drafts-unreadable`): no draft of this conversation can be sent from here. */
  unreadable: boolean;
  put: (callId: string, record: IMessageDraftRecord) => void;
  /** The record of a call is gone (Mark as not sent): the draft is open again. */
  drop: (callId: string) => void;
  reload: () => void;
}

const NO_DRAFTS: IMessageThreadDrafts = {
  conversationId: null,
  records: null,
  unreadable: false,
  put: () => {},
  drop: () => {},
  reload: () => {},
};

export const IMessageDraftsContext = createContext<IMessageThreadDrafts>(NO_DRAFTS);

/**
 * The iMessage draft records of a conversation, read once it shows a draft card, again on `reload`, and again when
 * an in-flight send settles (`sendsEnded`, pushed with the host state).
 */
export function useIMessageThreadDrafts(conversationId: string | null, hasDraft: boolean): IMessageThreadDrafts {
  const [records, setRecords] = useState<{
    id: string;
    drafts: Record<string, IMessageDraftRecord>;
    unreadable?: true;
  } | null>(null);
  const [nonce, setNonce] = useState(0);
  const sendsEnded = useChatHost().state?.imessage?.sendsEnded ?? 0;
  const want = hasDraft && conversationId !== null ? conversationId : null;

  useEffect(() => {
    if (want === null) return;
    let live = true;
    getJson<IMessageDraftsResponse>(`/imessage/conversations/${encodeURIComponent(want)}/drafts`).then(
      (reply) => {
        if (live) setRecords({ id: want, drafts: reply.drafts });
      },
      (error: unknown) => {
        if (!live) return;
        if (imessageDraftFailureOf(error) === 'drafts-unreadable') {
          setRecords({ id: want, drafts: {}, unreadable: true });
        } else {
          setRecords((was) => (was?.id === want ? was : { id: want, drafts: {} }));
        }
      },
    );
    return () => {
      live = false;
    };
  }, [want, nonce, sendsEnded]);

  const put = useCallback(
    (callId: string, record: IMessageDraftRecord): void => {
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

// ── iMessage draft confirmation card ────────────────────────────────────────────────────────────────────────────

function failureText(failure: IMessageDraftFailure): string {
  return fill(IMESSAGE.notSent, { reason: IMESSAGE.sendReasons[failure] });
}

function RecipientSummary({ fields }: { fields: IMessageDraftFields }): ReactElement {
  const primary = imessageRecipientLabel(fields);
  const showHandle = fields.handle !== null && fields.handle.trim() !== '' && fields.handle.trim() !== primary;
  const showGuid =
    fields.chatGuid !== null &&
    fields.chatGuid.trim() !== '' &&
    fields.chatGuid.trim() !== primary &&
    fields.chatGuid.trim() !== fields.handle?.trim();
  return (
    <div className={styles.recipientRow}>
      <span>{IMESSAGE.to}</span>
      <div className={styles.recipientMeta}>
        <span className={styles.recipientLine}>
          <span className={styles.recipientName}>{primary}</span>
          {showHandle ? <span className={styles.recipientHandle}>{fields.handle}</span> : null}
        </span>
        {showGuid ? <span className={styles.recipientGuid}>{fields.chatGuid}</span> : null}
      </div>
    </div>
  );
}

function StaticIMessageDraft(props: { fields: IMessageDraftFields; discarded: boolean }): ReactElement {
  const { fields, discarded } = props;
  return (
    <div className={styles.static} data-discarded={discarded ? '' : undefined}>
      <RecipientSummary fields={fields} />
      {fields.attachmentPath !== null ? (
        <span className={styles.attachmentChip} title={fields.attachmentPath}>
          <Paperclip size={12} strokeWidth={1.75} aria-hidden="true" />
          <span className={styles.attachmentName}>{attachmentBasename(fields.attachmentPath)}</span>
        </span>
      ) : null}
      {fields.text !== '' ? <p className={styles.staticBody}>{fields.text}</p> : null}
    </div>
  );
}

/**
 * Confirmation card for one `send_message` draft call. The user may edit the message text or remove an attachment,
 * then press Send, which runs a 5-second Undo countdown before calling `POST /imessage/conversations/:id/drafts/:call/send`.
 */
export function IMessageDraftCard({ entry, draft }: { entry: ToolEntry; draft: IMessageDraftFields }): ReactElement {
  const drafts = use(IMessageDraftsContext);
  const record = drafts.records?.[entry.id];
  const imessage = useChatHost().state?.imessage ?? null;
  const isRemoteSession = useRemoteSnapshot()?.isRemoteSession === true;

  const [fields, setFields] = useState<IMessageDraftFields>(draft);
  const [phase, dispatch] = useReducer(imessageDraftStep, IMESSAGE_DRAFT_START);
  const [failedOn, setFailedOn] = useState<'send' | 'discard'>('send');
  const [reopenFailed, setReopenFailed] = useState(false);
  const [promptingAutomation, setPromptingAutomation] = useState(false);
  const [status, setStatus] = useState('');
  const ran = useRef<IMessageDraftPhase | null>(null);
  const active = useRef(true);
  const bodyId = useId();
  const { conversationId, put, drop, reload } = drafts;

  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  const loaded = drafts.records !== null;
  useEffect(() => {
    if (record !== undefined && (phase.kind !== 'done' || phase.record !== record)) {
      dispatch({ type: 'record', record });
    } else if (record === undefined && loaded) {
      dispatch({ type: 'cleared' });
    }
  }, [record, phase, loaded]);

  useEffect(() => {
    if (ran.current === phase || conversationId === null) return;
    if (phase.kind !== 'sending' && phase.kind !== 'discarding' && phase.kind !== 'reopening') return;
    ran.current = phase;
    const base = `/imessage/conversations/${encodeURIComponent(conversationId)}/drafts/${encodeURIComponent(entry.id)}`;
    if (phase.kind === 'reopening') {
      setReopenFailed(false);
      mutate<IMessageDraftReopenReply>('POST', `${base}/not-sent`).then(
        () => {
          setFields((was) => imessageDoneFields(was, phase.record));
          drop(entry.id);
          dispatch({ type: 'reopened' });
          setStatus(IMESSAGE.reopenedStatus);
        },
        (error: unknown) => {
          dispatch({ type: 'failed', failure: imessageDraftFailureOf(error) });
          setReopenFailed(true);
          reload();
        },
      );
      return;
    }
    const request =
      phase.kind === 'sending'
        ? mutate<IMessageDraftReply>('POST', `${base}/send`, imessageSendBody(fields))
        : mutate<IMessageDraftReply>('POST', `${base}/discard`);
    request.then(
      (reply) => {
        put(entry.id, reply.draft);
        dispatch({ type: 'record', record: reply.draft });
        if (reply.draft.state === 'sent') {
          const to = imessageRecipientLabel({
            recipient: reply.draft.displayName ?? fields.recipient,
            handle: reply.draft.handle ?? fields.handle,
            target: reply.draft.target,
          });
          setStatus(fill(IMESSAGE.sentStatus, { to }));
        }
      },
      (error: unknown) => {
        const failure = imessageDraftFailureOf(error);
        setFailedOn(phase.kind === 'sending' ? 'send' : 'discard');
        dispatch({ type: 'failed', failure });
        if (imessageFailureNeedsRecords(failure)) reload();
      },
    );
  }, [phase, conversationId, entry.id, fields, put, drop, reload]);

  const block = imessageDraftBlock(imessage);
  const icon = <MessageCircle size={14} strokeWidth={1.75} />;

  const promptAutomation = (): void => {
    if (isRemoteSession || promptingAutomation) return;
    setPromptingAutomation(true);
    mutate<IMessageState>('POST', '/imessage/permissions/prompt', { permission: 'automation' }).then(
      () => {
        if (active.current) setPromptingAutomation(false);
      },
      () => {
        toast.error(IMESSAGE.loadError);
        if (active.current) setPromptingAutomation(false);
      },
    );
  };

  // Delivery unconfirmed: never Send again from here; offer Mark as not sent.
  const unknown =
    phase.kind === 'reopening'
      ? phase.record
      : phase.kind === 'done' && phase.record.state === 'unknown'
        ? phase.record
        : phase.kind === 'editing' && phase.failure === 'needs-check'
          ? null
          : undefined;
  if (unknown !== undefined) {
    const reopening = phase.kind === 'reopening';
    return (
      <InteractionCard
        icon={icon}
        title={IMESSAGE.draftTitle}
        meta={
          <Badge size="sm" tone="warning" dot>
            {IMESSAGE.badgeUnknown}
          </Badge>
        }
        warnings={[IMESSAGE.unknownLine, ...(reopenFailed ? [IMESSAGE.markNotSentFailed] : [])]}
        actions={
          <Button
            type="button"
            variant="ghost"
            size="sm"
            loading={reopening}
            disabled={reopening || unknown === null || conversationId === null}
            onClick={() => dispatch({ type: 'reopen' })}
          >
            {IMESSAGE.markNotSent}
          </Button>
        }
        busy={reopening}
      >
        <StaticIMessageDraft
          fields={unknown === null ? fields : imessageDoneFields(fields, unknown)}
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
        title={IMESSAGE.draftTitle}
        meta={
          <Badge size="sm" tone="warning" dot>
            {IMESSAGE.badgeSending}
          </Badge>
        }
        actions={
          <span className="inline-flex items-center gap-2 text-caption text-foreground">
            <MorphLoader size={14} status="loading" />
            {IMESSAGE.sendingNow}
          </span>
        }
        busy
      >
        <StaticIMessageDraft fields={fields} discarded={false} />
      </InteractionCard>
    );
  }

  if (phase.kind === 'done') {
    const done = phase.record;
    const sent = done.state === 'sent';
    const doneFields = imessageDoneFields(fields, done);
    return (
      <InteractionCard
        icon={icon}
        title={IMESSAGE.draftTitle}
        meta={
          sent ? (
            <Badge size="sm" tone="success" dot>
              {IMESSAGE.badgeSent}
            </Badge>
          ) : (
            <Badge size="sm" outline>
              {IMESSAGE.badgeDiscarded}
            </Badge>
          )
        }
        actions={
          sent ? (
            <p className="m-0 text-caption text-secondary">
              {fill(IMESSAGE.sentLine, { to: imessageRecipientLabel(doneFields), time: formatClock(done.at) })}
            </p>
          ) : (
            <p className="m-0 text-caption text-secondary">{IMESSAGE.discardedLine}</p>
          )
        }
      >
        <StaticIMessageDraft fields={doneFields} discarded={!sent} />
        <span role="status" className="sr-only">
          {status}
        </span>
      </InteractionCard>
    );
  }

  const counting = phase.kind === 'counting';
  const busy = counting || phase.kind === 'sending' || phase.kind === 'discarding';
  const warnings: string[] = [];
  if (block !== null) warnings.push(block.message);
  if (drafts.unreadable) warnings.push(IMESSAGE.draftRecordsUnreadable);
  if (phase.kind === 'editing' && phase.failure !== null) {
    const shown = failedOn === 'send' ? failureText(phase.failure) : IMESSAGE.discardFailed;
    const said =
      (block?.kind === 'no-automation' && phase.failure === 'no-automation') ||
      (drafts.unreadable && phase.failure === 'drafts-unreadable');
    if (!said) warnings.push(shown);
  }
  const emptyContent = fields.text.trim() === '' && fields.attachmentPath === null;

  const send = (): void => {
    setStatus(fill(IMESSAGE.sendingIn, { n: IMESSAGE_UNDO_MS / 1000 }));
    dispatch({ type: 'send', now: Date.now() });
  };

  let actions: ReactNode;
  if (counting) {
    actions = (
      <SendCountdown
        startedAt={phase.startedAt}
        sendingText={(seconds) => fill(IMESSAGE.sendingIn, { n: seconds })}
        undoLabel={IMESSAGE.undo}
        onDue={(now) => dispatch({ type: 'tick', now })}
        onUndo={() => {
          dispatch({ type: 'undo' });
          setStatus(IMESSAGE.undoStatus);
        }}
      />
    );
  } else if (phase.kind === 'sending') {
    actions = (
      <span className="inline-flex items-center gap-2 text-caption text-foreground">
        <MorphLoader size={14} status="loading" />
        {IMESSAGE.sendingNow}
      </span>
    );
  } else {
    const blocked = block !== null || drafts.unreadable;
    const primary =
      block?.kind === 'no-automation' && block.action.kind === 'prompt-automation' ? (
        <Button
          type="button"
          variant="primary"
          size="sm"
          loading={promptingAutomation}
          disabled={isRemoteSession || promptingAutomation}
          onClick={promptAutomation}
        >
          {block.action.label}
        </Button>
      ) : block?.kind === 'no-automation' && block.action.kind === 'open-automation' ? (
        <ButtonLink to={block.action.settingsPath} size="sm" variant="primary">
          {block.action.label}
        </ButtonLink>
      ) : (
        <Button
          type="button"
          variant="primary"
          size="sm"
          disabled={blocked || emptyContent || conversationId === null}
          onClick={send}
        >
          {phase.kind === 'editing' && phase.failure !== null && failedOn === 'send'
            ? IMESSAGE.tryAgain
            : IMESSAGE.send}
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
          {IMESSAGE.discard}
        </Button>
        {primary}
      </>
    );
  }

  const meta = (
    <Badge size="sm" tone="warning" dot>
      {busy && phase.kind !== 'discarding' ? IMESSAGE.badgeSending : IMESSAGE.badgeNotSent}
    </Badge>
  );

  return (
    <InteractionCard
      icon={icon}
      title={IMESSAGE.draftTitle}
      meta={meta}
      warnings={warnings}
      actions={actions}
      notes={[emptyContent && !busy ? IMESSAGE.needContent : IMESSAGE.onlyYou]}
      busy={phase.kind === 'sending' || phase.kind === 'discarding'}
    >
      <div className={styles.fields}>
        <RecipientSummary fields={fields} />
        <label htmlFor={bodyId} className="sr-only">
          {IMESSAGE.message}
        </label>
        <textarea
          id={bodyId}
          className={styles.body}
          value={fields.text}
          placeholder={IMESSAGE.messagePlaceholder}
          readOnly={busy}
          rows={4}
          onChange={(event) => setFields((was) => ({ ...was, text: event.target.value }))}
        />
        {fields.attachmentPath !== null ? (
          <span className={styles.attachmentChip} title={fields.attachmentPath}>
            <Paperclip size={12} strokeWidth={1.75} aria-hidden="true" />
            <span className={styles.attachmentName}>{attachmentBasename(fields.attachmentPath)}</span>
            <button
              type="button"
              className={styles.attachmentRemove}
              aria-label={IMESSAGE.removeAttachment}
              disabled={busy}
              onClick={() => setFields((was) => ({ ...was, attachmentPath: null }))}
            >
              <X size={12} strokeWidth={1.75} aria-hidden="true" />
            </button>
          </span>
        ) : null}
      </div>
      <span role="status" className="sr-only">
        {status}
      </span>
    </InteractionCard>
  );
}
