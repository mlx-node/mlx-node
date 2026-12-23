import { CornerDownLeft, X } from 'lucide-react';
import {
  type ReactElement,
  type RefObject,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import { useNavigate } from 'react-router-dom';

import { heldImages } from '../../../../../src/chat/attachment-rule.js';
import { isOtherDay } from '../../../../../src/personal/zone-time.js';
import { Composer, type ComposerNotice, type ComposerPhase } from '../../../components/arc-x/composer/composer';
import { IconButton } from '../../../components/arc-x/icon-button/icon-button';
import { QueueList } from '../../../components/arc-x/queue-list/queue-list';
import { subjectWords } from '../../../components/personal/subject';
import { THREAD } from '../../../components/personal/thread-strings';
import { DashboardApiError, mutate } from '../../../lib/api';
import { type ConversationState, entryShape, NO_QUEUE } from '../../../lib/chat-store';
import { CHAT, fill } from '../../../lib/chat-strings';
import { QUEUE_MAX } from '../../../lib/chat-types';
import { getTransportUp, subscribeConnection } from '../../../lib/connection';
import { personalProblem, postPrompt } from '../../../lib/personal/api';
import { useSettings } from '../../../lib/personal/lists';
import { withDetail } from '../../../lib/personal/problem-words';
import { useTimes } from '../../../lib/personal/times';
import { typingBeat } from '../../../lib/personal/typing';
import { toast } from '../../../lib/toast';
import { oneLine } from '../../../lib/web-tools';
import {
  type BlockAction,
  type Blocker,
  copyDetails,
  heldPictureChars,
  infoNotice,
  modeBlocker,
  sendFailure,
  type StripNotice,
} from '../../chat/blockers';
import { startModel } from '../../chat/composer-tools';
import { conversationPath } from '../../chat/conversation-actions';
import {
  type FailedSend,
  getDraftHostScope,
  readAttachments,
  readDraft,
  readFailed,
  subscribeDrafts,
  settleFailedInScope,
  writeAttachmentsInScope,
  writeFailedInScope,
} from '../../chat/drafts';
import { heldSentence, useQueueControls } from '../../chat/queue-actions';
import { useChatHost } from '../../chat/use-chat-host';
import { useNoLocalModels } from '../../chat/use-no-local-models';
import { PERSONAL_SETTINGS } from '../addresses';
import styles from './box.module.css';
import { draftPasted, editDraft, putDraft, setSubject, unknownParts, useDraftText, useSubject } from './draft';
import { isBoxFree, type ModelFacts, useMessageFiles } from './files';
import { PLACE } from './place';
import { isOfUser, sentAt } from './rows';
import {
  endSending,
  keepSubject,
  keepTaken,
  type OutMessage,
  type Sending,
  startSending,
  takeSending,
  takenWith,
  useTaken,
} from './sending';

/** The host opens a new session for the next message past this share of the window. */
const FULL_SHARE = 0.75;

/** What a message that waits for Try again was, beside its text and files. */
const failedParts = new WeakMap<FailedSend, OutMessage>();

/** Why no message can go now, with the panel and the button for it. */
export function useBlocker(): Blocker | null {
  const { state: host } = useChatHost();
  const isConnected = useSyncExternalStore(subscribeConnection, getTransportUp);
  const noModels = useNoLocalModels(host?.inference === 'stopped');
  return modeBlocker(isConnected, host, 'personal', noModels);
}

/** Runs the button of a notice or of the models panel. `failed`: what the buttons of a message that did not go do. */
export function useBlockAction(failed?: { retry: () => void; discard: () => void }): (action: BlockAction) => void {
  const navigate = useNavigate();
  const { state: host } = useChatHost();
  return ({ kind }) => {
    switch (kind) {
      case 'install':
        mutate('POST', '/chat/agent', { action: 'install' }).catch(() => undefined);
        break;
      case 'restart':
        mutate('POST', '/chat/agent', { action: 'restart', mode: 'personal' }).catch(() => undefined);
        break;
      case 'open-engine':
        void navigate('/engine');
        break;
      case 'open-models':
        void navigate('/models');
        break;
      case 'open-providers':
        void navigate('/providers');
        break;
      case 'copy-details':
        if (host === null) return;
        navigator.clipboard?.writeText(copyDetails(host, 'personal')).then(
          () => toast.success(CHAT.detailsCopied),
          () => undefined,
        );
        break;
      case 'pick-model':
        void navigate(PERSONAL_SETTINGS);
        break;
      case 'retry':
        failed?.retry();
        break;
      case 'discard':
        failed?.discard();
        break;
      default:
        break;
    }
  };
}

const NAME_CHARS = 28;

/** The notice of a message that waits beside a newer one names it: the box shows other words. */
function namedNotice(text: string, reason: string): string {
  const words = Array.from(oneLine(text));
  const name = words.length <= NAME_CHARS ? words.join('') : `${words.slice(0, NAME_CHARS).join('').trimEnd()}…`;
  const { notSent, keptNotSent } = THREAD.message;
  const rest = reason.startsWith(notSent) ? reason.slice(notSent.length).trim() : reason;
  return [fill(keptNotSent, { words: name }), rest].filter((part) => part !== '').join(' ');
}

function phaseOf(conv: ConversationState | null, isSending: boolean): ComposerPhase {
  if (conv?.turn != null) return conv.turn.phase;
  // A summary without a turn runs before the next message; Stop ends it as it ends an answer.
  if (conv?.compaction != null) return conv.compaction.phase === 'stopping' ? 'cancelling' : 'running';
  return isSending ? 'creating' : 'idle';
}

/** What the model of the next message takes, and how full the session is that it goes to. */
function useModelFacts(conv: ConversationState | null): ModelFacts {
  const { state: host } = useChatHost();
  const settings = useSettings().data;
  const times = useTimes();
  const wanted = settings?.modelId ?? null;
  const row =
    host?.models.find(({ id }) => id === wanted) ??
    host?.models.find(({ id }) => id === conv?.conversation.modelId) ??
    host?.models.find(({ id }) => id === startModel(host));
  const shape = conv === null ? null : entryShape(conv.entries).shape;
  const held = useMemo(
    () => (shape === null ? NOTHING_HELD : { heldPictures: heldPictureChars(shape), heldImages: heldImages(shape) }),
    [shape],
  );
  const windowTokens = row?.contextTokens ?? null;
  const used = conv?.contextUsed ?? null;
  const lastAt = shape?.at(-1)?.ts ?? 0;
  // Another day or a full session: the next message begins an empty one.
  const isFresh =
    lastAt > 0 &&
    (isOtherDay(lastAt, times.now, times.zone) ||
      (used !== null && windowTokens !== null && used >= windowTokens * FULL_SHARE));
  return {
    seesImages: row?.images === true,
    windowTokens,
    family: row?.family ?? null,
    contextUsed: isFresh ? null : used,
    ...(isFresh ? NOTHING_HELD : held),
  };
}

const NOTHING_HELD = { heldPictures: 0, heldImages: 0 };

export interface ThreadBoxProps {
  /** Sends a message that is not in the box, as the buttons under an answer do. The words in the box stay. */
  sendRef: RefObject<((text: string) => void) | null>;
  /** Lets an answer that was too long go on. */
  goOnRef: RefObject<(() => void) | null>;
  name: string;
  /** The session that took the last message; null before the first one. */
  liveId: string | null;
  conv: ConversationState | null;
  /** How many entries of that session the page shows: what it has before its stream is there. */
  drawn: number;
  /** The message that is on its way. */
  sending: Sending | null;
  boxRef: RefObject<HTMLTextAreaElement | null>;
  announce: (sentence: string) => void;
  /** A message goes out now. */
  onSent: () => void;
  /** The page says why nothing works in another place. */
  isBlockerSaid: boolean;
}

/** The message box of the thread: the Composer of Chat with files, queue and Stop, and the draft of the place. */
export function ThreadBox({
  sendRef,
  goOnRef,
  name,
  liveId,
  conv,
  drawn,
  sending,
  boxRef,
  announce,
  onSent,
  isBlockerSaid,
}: ThreadBoxProps): ReactElement {
  const { state: host } = useChatHost();
  const text = useDraftText();
  const subject = useSubject();
  const failed = useSyncExternalStore(subscribeDrafts, () => readFailed(PLACE));
  const taken = useTaken();
  const [strip, setStrip] = useState<StripNotice | null>(null);
  const [seenEnd, setSeenEnd] = useState<ConversationState['lastEnd']>(conv?.lastEnd ?? null);
  const model = useModelFacts(conv);
  const isOpen = useRef(true);
  useEffect(() => {
    isOpen.current = true;
    return () => {
      isOpen.current = false;
    };
  }, []);
  const focusBox = useCallback(() => {
    requestAnimationFrame(() => boxRef.current?.focus({ preventScroll: true }));
  }, [boxRef]);

  const files = useMessageFiles({ model, focusBox, announce });
  const blocker = useBlocker();
  const phase = phaseOf(conv, sending !== null);
  const isBusy = phase !== 'idle';
  const queue = conv?.queue ?? NO_QUEUE;
  const keepEdit = useCallback((_: string, words: string): boolean => {
    if (!isBoxFree(getDraftHostScope())) return false;
    putDraft(words);
    return true;
  }, []);
  const controls = useQueueControls(liveId, queue, announce, keepEdit);

  /** Puts a message that did not go back into the box, or keeps it for Try again when the box has a newer one. */
  const giveBack = useCallback((scope: string, out: OutMessage, notice: StripNotice | null): void => {
    const restored = isBoxFree(scope);
    if (restored) {
      putDraft(out.text, out.pasted);
      writeAttachmentsInScope(scope, PLACE, out.files);
      setSubject(out.about);
      if (isOpen.current) {
        setStrip(
          notice === null ? null : { ...notice, action: notice.action?.kind === 'retry' ? undefined : notice.action },
        );
        return;
      }
    }
    if (notice === null && restored) return;
    const base = notice ?? { tone: 'danger' as const, text: THREAD.message.notSent };
    const kept: StripNotice = {
      ...base,
      text: namedNotice(out.text, base.text),
      action: { label: CHAT.tryAgain, kind: 'retry' },
      secondary: { label: THREAD.message.discard, kind: 'discard' },
    };
    const record: FailedSend = {
      text: out.text,
      files: out.files,
      strip: restored ? base : kept,
      restored,
    };
    failedParts.set(record, out);
    writeFailedInScope(scope, PLACE, record);
  }, []);

  /** Why the host takes no message now; null when a second try can work. */
  const refusal = (error: unknown): StripNotice | null => {
    const { reason, code } = error instanceof DashboardApiError ? error : {};
    if (reason === undefined && code !== 'E_PAYLOAD_TOO_LARGE') return null;
    const outcome = sendFailure(reason, code, 'personal', undefined, undefined, host?.agent.canInstall !== false);
    return 'strip' in outcome ? outcome.strip : { tone: 'warning', text: outcome.toast };
  };

  const send = async (out: OutMessage): Promise<void> => {
    const scope = getDraftHostScope();
    const next: Sending = {
      ...out,
      from: liveId,
      base: conv?.entries.length ?? drawn,
      taken: null,
      ts: Date.now(),
    };
    setStrip(null);
    files.clearNote();
    setSeenEnd(conv?.lastEnd ?? null);
    // While an answer runs the message waits in the queue, and the list over the box shows it.
    if (!isBusy) startSending(scope, next);
    onSent();
    try {
      const { conversationId, reply } = await postPrompt({
        text: out.text,
        pasted: [...out.pasted],
        ...(out.inputs.length === 0 ? {} : { attachments: [...out.inputs] }),
        ...(out.about === null ? {} : { about: `message:${out.about.id}` }),
      });
      keepTaken(scope, out, 'queued' in reply);
      if ('queued' in reply) {
        endSending(scope, next);
        announce(fill(CHAT.queue.status.queued, { n: queue.items.length + 1 }));
      } else {
        takeSending(scope, next, { sessionId: conversationId, turnId: reply.turnId });
        announce(CHAT.status.sent);
      }
    } catch (error) {
      endSending(scope, next);
      const problem = personalProblem(error);
      let notice = refusal(error);
      if (notice === null) {
        // The message it answers was deleted meanwhile; the words can still go.
        const isAnswerLess = problem === 'gone' && out.about !== null;
        if (isAnswerLess) out = { ...out, about: null };
        const text = isAnswerLess ? THREAD.message.aboutGone : withDetail(THREAD.message.notSent, error);
        notice = { tone: 'danger', text, action: { label: CHAT.tryAgain, kind: 'retry' } };
      }
      giveBack(scope, out, notice);
      if (!isOpen.current) toast.error(notice.text);
    }
  };

  const queueFull = isBusy && queue.count >= QUEUE_MAX;
  const blocked = blocker?.reason ?? files.problem ?? undefined;
  const sendDraft = (): void => {
    const draft = readDraft(PLACE);
    if (draft.trim() === '' || blocked !== undefined || queueFull || phase === 'creating') return;
    const held = readAttachments(PLACE);
    const out: OutMessage = {
      text: draft,
      pasted: draftPasted(),
      files: held,
      inputs: files.inputs(),
      about: subject,
    };
    const scope = getDraftHostScope();
    if (failed?.restored === true) settleFailedInScope(scope, PLACE, failed);
    putDraft('', []);
    writeAttachmentsInScope(scope, PLACE, []);
    setSubject(null);
    void send(out);
  };
  const sendAgain = (): void => {
    const record = readFailed(PLACE);
    const out = record === null ? undefined : failedParts.get(record);
    if (record === null || out === undefined || blocked !== undefined || phase === 'creating') return;
    settleFailedInScope(getDraftHostScope(), PLACE, record);
    void send(out);
  };
  useLayoutEffect(() => {
    sendRef.current = (words) => {
      if (blocker !== null || queueFull || phase === 'creating') return;
      const kept = takenWith(words, taken);
      void send(kept ?? { text: words, pasted: unknownParts(words), files: [], inputs: [], about: null });
    };
  });
  const isGoingOn = useRef(false);
  useLayoutEffect(() => {
    // The word is no message: it has no bubble, and it never comes back into the box.
    goOnRef.current = () => {
      if (blocker !== null || isBusy || isGoingOn.current) return;
      isGoingOn.current = true;
      setStrip(null);
      setSeenEnd(conv?.lastEnd ?? null);
      onSent();
      postPrompt({ text: CHAT.continuePrompt, pasted: [] })
        .catch((error: unknown) => {
          const notice = refusal(error) ?? { tone: 'danger', text: withDetail(THREAD.message.notContinued, error) };
          if (isOpen.current) setStrip(notice);
          else toast.error(notice.text);
        })
        .finally(() => (isGoingOn.current = false));
    };
  });
  const discard = (): void => {
    if (failed === null) return;
    settleFailedInScope(getDraftHostScope(), PLACE, failed);
    announce(THREAD.message.discarded);
    focusBox();
  };

  // The message is in the thread, or its turn ended before the agent took it: then it comes back.
  const shownEnd = conv?.lastEnd ?? null;
  useLayoutEffect(() => {
    if (sending === null || conv === null || conv.conversation.id !== liveId) return;
    const at = sentAt(liveId, conv.entries, sending);
    if (at !== -1) {
      if (sending.about !== null) {
        keepSubject(liveId, conv.entries.slice(0, at).filter(isOfUser).length, subjectWords(sending.about));
      }
      endSending(getDraftHostScope(), sending);
    } else if (sending.taken !== null && conv.turn === null && conv.lastEnd?.turnId === sending.taken.turnId) {
      endSending(getDraftHostScope(), sending);
      const { failure, outcome } = conv.lastEnd;
      if (failure !== undefined && outcome === undefined) giveBack(getDraftHostScope(), sending, null);
    }
  }, [sending, conv, liveId, giveBack]);

  const endFailure = shownEnd?.outcome === undefined && shownEnd !== seenEnd ? shownEnd?.failure : undefined;
  let endStrip: StripNotice | null = null;
  if (endFailure !== undefined) {
    const outcome = sendFailure(
      endFailure.code,
      undefined,
      'personal',
      undefined,
      conv?.conversation.modelId,
      host?.agent.canInstall !== false,
    );
    if ('strip' in outcome) {
      const { action, ...rest } = outcome.strip;
      endStrip = { ...rest, action: action?.kind === 'retry' ? undefined : action };
    }
  }
  const act = useBlockAction({ retry: sendAgain, discard });
  const shown =
    (isBlockerSaid ? undefined : blocker?.notice) ??
    // Of the message that came back into the box first; then of one that waits beside it.
    strip ??
    failed?.strip ??
    endStrip ??
    infoNotice(host, 'personal') ??
    undefined;
  const actionOf = (action: BlockAction | undefined): ComposerNotice['action'] =>
    action === undefined ? undefined : { label: action.label, onSelect: () => act(action) };

  const stop = (): void => {
    if (liveId === null || phase === 'cancelling' || !isBusy) return;
    mutate('POST', `${conversationPath(liveId)}/cancel`).catch(() => toast.error(CHAT.sendErrors.other[0]));
  };

  return (
    <Composer
      value={text}
      onValueChange={(value, edit) => {
        editDraft(value, edit ?? { kind: '', caret: value.length });
        if (value !== '') typingBeat();
        if (strip !== null) setStrip(null);
        files.clearNote();
        if (failed?.restored === true) settleFailedInScope(getDraftHostScope(), PLACE, failed);
        setSeenEnd(shownEnd);
      }}
      placeholder={
        subject !== null
          ? THREAD.message.placeholderAnswer
          : files.held.length > 0
            ? CHAT.attach.placeholder
            : fill(THREAD.message.placeholder, { name })
      }
      phase={phase}
      onSend={sendDraft}
      onQueue={sendDraft}
      onStop={stop}
      blocked={blocked}
      queueOff={queueFull ? CHAT.queue.full : undefined}
      notice={
        shown === undefined
          ? undefined
          : { ...shown, action: actionOf(shown.action), secondary: actionOf(shown.secondary) }
      }
      about={
        subject === null ? undefined : (
          <p className={styles.about}>
            <CornerDownLeft size={14} strokeWidth={1.75} aria-hidden="true" />
            <span className={styles.aboutText} title={subjectWords(subject)}>
              {fill(THREAD.about, { what: subjectWords(subject) })}
            </span>
            <IconButton
              label={THREAD.aboutClose}
              icon={<X size={14} strokeWidth={1.75} />}
              onClick={() => {
                setSubject(null);
                focusBox();
              }}
            />
          </p>
        )
      }
      queue={
        queue.items.length === 0 ? undefined : (
          <QueueList
            items={queue.items}
            held={heldSentence(queue.held, host, liveId, 'personal')}
            waits={null}
            editing={controls.editing}
            onEditingChange={controls.setEditing}
            onSave={controls.save}
            onRemove={controls.remove}
            onClear={controls.clear}
            onSendNext={controls.sendNext}
            onFocusOut={focusBox}
          />
        )
      }
      onEditLast={queue.items.length === 0 ? undefined : () => controls.setEditing(queue.items.at(-1)!.id)}
      onCancelEdit={controls.editing === null ? undefined : () => controls.setEditing(null)}
      tools={files.button}
      textareaRef={boxRef}
      attachments={files.strip}
      onFiles={files.add}
    />
  );
}
