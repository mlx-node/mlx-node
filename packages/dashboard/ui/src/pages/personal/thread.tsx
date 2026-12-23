import { PanelRight } from 'lucide-react';
import { type ReactElement, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';

import {
  CHAT_BARE_RAIL_DOCK_WIDTH,
  ChatFrame,
  JumpButton,
  useChatLayout,
} from '../../components/arc-x/chat-frame/chat-frame';
import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { UndoToast } from '../../components/arc-x/undo-toast/undo-toast';
import type { ChatThreadProps, TurnAction } from '../../components/chat-thread';
import { newestProposals, type NewestProposals, NewestProposalsContext } from '../../components/personal/proposals';
import { THREAD } from '../../components/personal/thread-strings';
import { type MessageHandlers, MessageHandlersContext } from '../../components/personal/use-message-answer';
import type { ConversationState } from '../../lib/chat-store';
import { cn } from '../../lib/cn';
import { useSettings } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { byTime } from '../../lib/personal/place-cards';
import { usePersonalValue } from '../../lib/personal/state';
import { useTimes } from '../../lib/personal/times';
import type { PersonalMessage, PersonalState } from '../../lib/personal/types';
import { changeJobInput } from '../../lib/personal/writes';
import { useStickToBottom } from '../../lib/stick-to-bottom';
import { toast } from '../../lib/toast';
import { useScrollRoot } from '../../shell/scroll-root';
import { useChatHost } from '../chat/use-chat-host';
import { PERSONAL_SETTINGS } from './addresses';
import { PersonalBarActions } from './layout';
import { LoadProblem } from './live-list';
import { useNoticesStrip } from './notices-blocked';
import { aimOf, useAim } from './thread/aim';
import { ThreadBox, useBlocker } from './thread/box';
import { putDraft, setSubject } from './thread/draft';
import { EmptyThread } from './thread/empty';
import { useLooking } from './thread/looking';
import { useSayNews } from './thread/news';
import { NotSet } from './thread/not-set';
import { type LiveFacts, PartView, withSent } from './thread/part-view';
import { type ShownPart, useThreadOpen } from './thread/parts';
import { PauseMenu } from './thread/pause-menu';
import { isOfUser, lastSaid, sentAt, useKeptRows } from './thread/rows';
import { useFocusRoom } from './thread/scroll-room';
import { ThreadSearch } from './thread/search';
import { useNewSince, useReadWhenSeen } from './thread/seen';
import { takenWith, useLiveId, useSending, useTaken } from './thread/sending';
import { ShowEarlier } from './thread/show-earlier';
import { StatusLine } from './thread/status';
import styles from './thread/thread.module.css';
import { useTodayRail } from './thread/today-rail';
import { Today } from './today';

const LOADING = (
  <div className="grid gap-3" aria-busy="true">
    <span className="sr-only">{PERSONAL.loading}</span>
    <span className="flex justify-end">
      <Placeholder width="40%" height={36} radius="panel" />
    </span>
    <Placeholder width="90%" />
    <Placeholder width="70%" />
    <Placeholder height="7rem" radius="panel" />
  </div>
);

/** What the pending row of the thread says of the engine. */
function useThreadHost(): Pick<LiveFacts, 'host' | 'modelSize'> {
  const { state } = useChatHost();
  const inference = state?.inference;
  const loading = state?.loading;
  const resident = state?.resident;
  const answers = state?.answers;
  const requests = state?.requests;
  const appEnds = state?.appEnds;
  const models = state?.models;
  const host = useMemo<ChatThreadProps['host']>(
    () =>
      inference === undefined || loading === undefined || resident === undefined || answers === undefined
        ? null
        : { inference, loading, resident, answers, requests, appEnds },
    [inference, loading, resident, answers, requests, appEnds],
  );
  const modelSize = useCallback(
    (id: string) =>
      models?.find((model) => model.id === id)?.sizeBytes ??
      resident?.find((entry) => entry.modelId === id)?.sizeBytes ??
      null,
    [models, resident],
  );
  return { host, modelSize };
}

/** Jobs whose messages do not notify any more, until Undo runs out of time. */
interface Quieted {
  key: string;
  kind: string;
  jobId: string;
}

function useQuieted(): {
  entries: readonly Quieted[];
  quieted: ReadonlySet<string>;
  add: (message: PersonalMessage) => void;
  undo: (entries: readonly Quieted[]) => Promise<void>;
  close: (entries: readonly Quieted[]) => void;
} {
  const [entries, setEntries] = useState<readonly Quieted[]>([]);
  const [quieted, setQuieted] = useState<ReadonlySet<string>>(() => new Set());
  return {
    entries,
    quieted,
    add: useCallback(({ id, kind, jobId }: PersonalMessage) => {
      if (jobId === null) return;
      setQuieted((now) => new Set(now).add(id));
      setEntries((now) => [...now.filter(({ key }) => key !== id), { key: id, kind, jobId }]);
    }, []),
    undo: useCallback(async (back: readonly Quieted[]) => {
      await Promise.all(
        [...new Set(back.map(({ jobId }) => jobId))].map((id) => changeJobInput(id, { delivery: 'message' })),
      );
      setQuieted((now) => new Set([...now].filter((id) => !back.some(({ key }) => key === id))));
    }, []),
    close: useCallback((gone: readonly Quieted[]) => {
      setEntries((now) => now.filter((entry) => !gone.some(({ key }) => key === entry.key)));
    }, []),
  };
}

/**
 * Keeps the first part where it stands when an older one opens above it. The parts are found by `data-part`; what is
 * above them is measured after each render, so only what came with this one moves the page.
 */
function useKeptPlace(root: HTMLElement | null, column: { current: HTMLElement | null }, firstId: string | null): void {
  const was = useRef<{ id: string; offset: number } | null>(null);
  /** The place as the user left it: away from the top the browser moves it too, before this can measure. */
  const top = useRef(0);
  useEffect(() => {
    if (root === null) return;
    const onScroll = (): void => {
      top.current = root.scrollTop;
    };
    onScroll();
    root.addEventListener('scroll', onScroll, { passive: true });
    return () => root.removeEventListener('scroll', onScroll);
  }, [root]);
  useLayoutEffect(() => {
    const box = column.current;
    if (root === null || box === null || firstId === null) return;
    const offsetOf = (id: string): number | null => {
      const part = box.querySelector(`[data-part="${CSS.escape(id)}"]`);
      // By its first turn: a line above it, such as its day, can go when an older part has the same.
      const place = part?.querySelector('[data-turn]') ?? part;
      return place === null ? null : place.getBoundingClientRect().top + root.scrollTop;
    };
    const before = was.current;
    if (before !== null && before.id !== firstId) {
      const now = offsetOf(before.id);
      if (now !== null) root.scrollTop = top.current + now - before.offset;
    }
    const offset = offsetOf(firstId);
    was.current = offset === null ? null : { id: firstId, offset };
  });
}

/** The status line names the engine or the model that is missing, so the message box does not say it again. */
function saysEngine(state: PersonalState | null): boolean {
  if (state === null || state.now.running !== null) return false;
  const why = state.now.waiting?.why;
  return why === 'engine-off' || why === 'no-model';
}

const isEmptyPart = ({ entries, messages }: ShownPart): boolean => entries.length + messages.length === 0;

/** The one conversation with Personal, its messages in their places, and Today beside it. */
export default function Thread(): ReactElement {
  const root = useScrollRoot();
  const still = useStaticMotion();
  const times = useTimes();
  const name = usePersonalValue((state) => state?.agentName ?? PERSONAL.title);
  const notSet = usePersonalValue((state) => state?.notSet ?? null);
  const isEngineSaid = usePersonalValue(saysEngine);
  const liveId = useLiveId();
  const sending = useSending();
  const { parts: open, place, isLoading, error, reload, earlier, conversation } = useThreadOpen(liveId);
  const conv: ConversationState | null = conversation.state?.conversation.id === liveId ? conversation.state : null;
  const threadHost = useThreadHost();

  const [status, setStatus] = useState({ n: 0, text: '' });
  const announce = useCallback((text: string) => setStatus(({ n }) => ({ n: n + 1, text })), []);

  /** The cards before the first message of the user; null until the first page has them. */
  const [alone, setAlone] = useState<readonly PersonalMessage[] | null>(null);
  // The message on its way stands where the stream will have it.
  const drawn = useMemo(() => {
    if (sending === null) return open;
    const last = open.at(-1);
    if (last?.id === liveId) return [...open.slice(0, -1), withSent(last, sending)];
    const first: ShownPart = {
      id: liveId ?? 'new',
      part: null,
      entries: [],
      turns: [],
      messages: [],
      about: new Map(),
      transcriptError: null,
      isLive: true,
    };
    return [...open, withSent(first, sending)];
  }, [open, sending, liveId]);
  // The cards of the first page stay above the first message until its part has them.
  const parts = useMemo(
    () =>
      alone !== null && drawn.length === 1 && drawn[0]!.messages.length === 0
        ? [{ ...drawn[0]!, messages: alone }]
        : drawn,
    [alone, drawn],
  );

  const isFirst =
    !isLoading && error === null && !earlier.hasMore && parts.every(({ entries }) => entries.length === 0);
  const messages = useMemo(
    () => (isFirst ? [...(alone ?? [])] : parts.flatMap((part) => part.messages)).sort(byTime),
    [isFirst, alone, parts],
  );
  const looking = useLooking();
  const unread = messages.filter(({ read }) => !read);
  // Older parts come one by one at first, and the first unread card can be in the last of them.
  const newSince = useNewSince(isLoading ? [] : unread, looking);
  const rows = useKeptRows(parts, { date: times.date, newFrom: newSince.from });

  // Where things are.
  const frame = useRef<HTMLDivElement>(null);
  const column = useRef<HTMLDivElement | null>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  const dock = useRef<HTMLDivElement | null>(null);
  const isReady = !isLoading;
  const isShown = isFirst ? alone !== null : isReady;
  const stick = useStickToBottom(root, place, {
    newest: isShown ? [lastSaid(parts), messages.at(-1)?.id] : null,
  });
  useSayNews(isShown ? messages : null, {
    newestAt: parts.findLast(({ entries }) => entries.length > 0)?.entries.at(-1)?.ts ?? 0,
    announce,
  });
  const { contentRef, dockRef, pin } = stick;
  const bindDock = useCallback(
    (node: HTMLDivElement | null) => {
      dock.current = node;
      dockRef(node);
    },
    [dockRef],
  );
  const [columnNode, setColumnNode] = useState<HTMLElement | null>(null);
  // The first page is read from its start; one with news of days without a message, from its end.
  const isFollowed = !isFirst || (alone ?? []).length > 1;
  useLayoutEffect(() => {
    if (root !== null && !isFollowed) root.scrollTop = 0;
  }, [root, isFollowed]);
  const bindColumn = useCallback(
    (node: HTMLDivElement | null) => {
      column.current = node;
      setColumnNode(node);
      contentRef(isFollowed ? node : null);
    },
    [contentRef, isFollowed],
  );
  // Once the message is drawn: its lines that went with it would count as a scroll of the user.
  const [sends, setSends] = useState(0);
  useLayoutEffect(() => {
    if (sends > 0) pin();
  }, [sends, pin]);
  useKeptPlace(root, column, parts[0]?.id ?? null);
  const say = useCallback((sentence: string) => void toast.info(sentence), []);
  const { goTo, isOnTheWay, shown } = useAim({ root, column, parts, earlier, isReady, still, say });
  const statusLine = useRef<HTMLDivElement>(null);
  useFocusRoom(root, columnNode, { top: statusLine, bottom: dock });
  // The strip over the thread moves the place where the status line stops.
  const hasStrip = useNoticesStrip();
  const [under, setUnder] = useState(0);
  useLayoutEffect(() => {
    if (statusLine.current !== null) setUnder(Number.parseFloat(getComputedStyle(statusLine.current).top) || 0);
  }, [columnNode, hasStrip]);
  useReadWhenSeen(root, columnNode, {
    looking,
    keep: isReady ? unread.map(({ id }) => id).join(' ') : '',
    under,
    covered: dock.current?.offsetHeight ?? 0,
  });

  // An address of a message or of a part is used once.
  const [params, setParams] = useSearchParams();
  const wantedMessage = params.get('m');
  const wantedPart = params.get('part');
  useEffect(() => {
    if (wantedMessage === null && wantedPart === null) return;
    if (wantedMessage !== null) goTo({ type: 'message', id: wantedMessage });
    else if (wantedPart !== null) goTo({ type: 'part', sessionId: wantedPart });
    setParams(
      (now) => {
        const next = new URLSearchParams(now);
        next.delete('m');
        next.delete('part');
        return next;
      },
      { replace: true },
    );
  }, [wantedMessage, wantedPart, goTo, setParams]);

  const { railDocked } = useChatLayout(frame, CHAT_BARE_RAIL_DOCK_WIDTH);
  const rail = useTodayRail(railDocked);
  const todayButton = useRef<HTMLButtonElement>(null);

  const focusBox = useCallback(() => {
    requestAnimationFrame(() => {
      const node = box.current;
      node?.focus({ preventScroll: true });
      node?.setSelectionRange(node.value.length, node.value.length);
    });
  }, []);
  // Who comes to the page can write at once. The focus comes from the page change alone, never from what has it now.
  const isNamed = useRef(wantedMessage !== null || wantedPart !== null);
  useEffect(() => {
    if (isNamed.current || window.matchMedia?.('(pointer: coarse)').matches) return;
    // After the page change has put the focus on the page.
    const timer = setTimeout(() => {
      const at = document.activeElement;
      if (at === document.body || at === root) box.current?.focus({ preventScroll: true });
    }, 0);
    return () => clearTimeout(timer);
  }, [root]);

  const quiet = useQuieted();
  const isBriefOff = useSettings().data?.brief.on === false;
  const { quieted, add: onQuieted } = quiet;
  const handlers = useMemo<MessageHandlers>(
    () => ({
      onAnswer: (message) => {
        setSubject(message);
        focusBox();
      },
      onQuieted,
      quieted,
      announce,
    }),
    [focusBox, onQuieted, quieted, announce],
  );
  const places = newestProposals(parts.map(({ id, entries }) => ({ sessionId: id, entries })));
  const placesKey = JSON.stringify([...places]);
  const proposals = useMemo<NewestProposals>(
    () => ({ places, onShow: (place) => goTo({ type: 'proposal', place }) }),
    // The same places by their words.
    [placesKey, goTo],
  );

  const isSending = sending !== null && (conv === null || sentAt(conv.conversation.id, conv.entries, sending) === -1);
  const send = useRef<((text: string) => void) | null>(null);
  const goOn = useRef<(() => void) | null>(null);
  const navigate = useNavigate();
  const onTurnAction = useCallback(
    (action: TurnAction) => {
      if (action.kind === 'pick-model') void navigate(PERSONAL_SETTINGS);
      else if (action.kind === 'send-again') send.current?.(action.text);
      else if (action.kind === 'continue') goOn.current?.();
    },
    [navigate],
  );
  const blocked = useBlocker()?.reason;
  const taken = useTaken();
  const asked = conv?.entries.findLast(isOfUser);
  const keptFor = asked?.kind === 'user' ? (takenWith(asked.text, taken)?.text ?? null) : null;
  const live = useMemo<LiveFacts>(
    () => ({
      conv,
      asOfMs: conversation.asOfMs,
      isSending,
      ...threadHost,
      onStatus: announce,
      onTurnAction,
      blocked,
      keptFor,
    }),
    [
      conv,
      conversation.asOfMs,
      isSending,
      threadHost.host,
      threadHost.modelSize,
      announce,
      onTurnAction,
      blocked,
      keptFor,
    ],
  );

  let body: ReactElement;
  if (isLoading) body = LOADING;
  else if (error !== null && parts.length === 0) {
    body = (
      <LoadProblem
        title={PERSONAL.load.thread}
        live={{
          data: null,
          error,
          isLoading: false,
          isRefreshing: false,
          isLoadingMore: false,
          reload,
          loadMore: reload,
        }}
      />
    );
  } else if (isFirst) {
    body = (
      <EmptyThread
        name={name}
        onMessages={setAlone}
        onStart={(text) => {
          putDraft(text, []);
          focusBox();
        }}
      />
    );
  } else {
    body = (
      <>
        <ShowEarlier earlier={earlier} firstId={parts[0]?.id ?? null} announce={announce} />
        {parts.map((part, index) =>
          isEmptyPart(part) && part.id !== liveId ? null : (
            <PartView
              key={part.id}
              part={part}
              rows={rows[index]!}
              name={name}
              live={part.isLive ? live : null}
              end={
                notSet !== null && notSet.sessionId === part.id && !isSending && conv?.turn == null ? (
                  <NotSet key={notSet.at} text={notSet.text} wish={notSet.wish} onClose={focusBox} />
                ) : undefined
              }
            />
          ),
        )}
      </>
    );
  }

  return (
    <MessageHandlersContext.Provider value={handlers}>
      <NewestProposalsContext.Provider value={proposals}>
        <PersonalBarActions>
          <ThreadSearch name={name} isBusy={isOnTheWay} onOpen={(hit) => goTo(aimOf(hit))} />
          <IconButton
            ref={todayButton}
            label={rail.isOpen ? THREAD.today.close : THREAD.today.open}
            icon={<PanelRight size={16} strokeWidth={1.75} />}
            aria-expanded={rail.isOpen}
            onClick={() => {
              // The sheet gives the focus back to this button, unless a row of it leads elsewhere.
              shown.current = null;
              rail.toggle();
            }}
          />
          <PauseMenu />
        </PersonalBarActions>
        <div ref={frame}>
          <ChatFrame
            rail={{
              label: THREAD.today.title,
              docked: railDocked,
              open: rail.isOpen,
              onOpenChange: rail.setSheet,
              closeFocus: () => shown.current ?? todayButton.current,
              content: (
                <Today
                  isDocked={railDocked}
                  onOpenMessage={(id) => {
                    if (!railDocked) rail.setSheet(false);
                    goTo({ type: 'message', id });
                  }}
                />
              ),
            }}
            jump={
              stick.showJump && !isFirst ? (
                <JumpButton
                  fresh={stick.fresh}
                  onJump={(button) => {
                    const hadFocus = document.activeElement === button;
                    stick.jump();
                    if (hadFocus) box.current?.focus({ preventScroll: true });
                  }}
                />
              ) : undefined
            }
            dock={
              <div ref={bindDock}>
                <div className={styles.undo}>
                  <UndoToast
                    entries={quiet.entries}
                    kinds={isBriefOff ? THREAD.undoKinds.silent : THREAD.undoKinds.brief}
                    onUndo={quiet.undo}
                    onClose={quiet.close}
                    placement="container"
                  />
                </div>
                <ThreadBox
                  sendRef={send}
                  goOnRef={goOn}
                  name={name}
                  liveId={liveId}
                  conv={conv}
                  drawn={open.findLast(({ id }) => id === liveId)?.entries.length ?? 0}
                  sending={sending}
                  boxRef={box}
                  announce={announce}
                  isBlockerSaid={isFirst || isEngineSaid}
                  onSent={() => {
                    newSince.clear();
                    setSends((count) => count + 1);
                  }}
                />
              </div>
            }
          >
            <StatusLine ref={statusLine} />
            <div ref={bindColumn} className={cn(styles.column, 'grid min-w-0 gap-6')}>
              {body}
            </div>
          </ChatFrame>
        </div>
        <div role="status" aria-live="polite" className="sr-only">
          <span key={status.n}>{status.text}</span>
        </div>
      </NewestProposalsContext.Provider>
    </MessageHandlersContext.Provider>
  );
}
