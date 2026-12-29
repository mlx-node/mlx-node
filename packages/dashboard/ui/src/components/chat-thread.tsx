import type { UiEvent } from '@mlx-node/genui/types';
import { BellRing, CircleHelp, Cpu, FileText, RotateCw } from 'lucide-react';
import {
  createContext,
  Fragment,
  memo,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
} from 'react';
import { Link } from 'react-router-dom';

import {
  progressOf,
  transcriptOpens,
  transcriptPath,
  wakeReportOf,
  wakeReportsOf,
  type WakeTask,
} from '../lib/activity';
import {
  type AgentAsk,
  agentButtons,
  agentLiveOf,
  anyButton,
  type AgentRow as AgentRowData,
  agentState,
  runAgents,
  stoppedByYou,
  subagentRows,
} from '../lib/agents';
import type { AppEndContext } from '../lib/app-ends';
import { browserCallOf, browserNotAllowedCalls, isBrowserDeniedNote, lastBrowserCall } from '../lib/browser-tools';
import { entryShape, type ConversationState } from '../lib/chat-store';
import { CHAT, fill } from '../lib/chat-strings';
import {
  answerMarkdown,
  compactionDetail,
  continuingTurn,
  engineNote,
  engineWait,
  fullLimit,
  hookHeadline,
  hookWaitLine,
  hookWhen,
  isSideEntry,
  loadFor,
  loadVariant,
  messagePages,
  modelHeadline,
  openRetry,
  pendingRow,
  pictureFolds,
  pictureHeadline,
  retryLine,
  retryReading,
  mountedFor,
  shownSwitches,
  splitTurns,
  thoughtDuration,
  turnOutcome,
  turnPrompt,
  turnStartedAt,
  turnStats,
  turnStatsTitle,
  turnIndexOf,
  type EngineRequest,
  type OutcomeLine,
  type ReadCounts,
  type RetryNotice,
  type ThreadTurn,
} from '../lib/chat-turns';
import type {
  PermissionMark,
  ChatHostState,
  ChatMode,
  CompactionState,
  ConversationNotice,
  HookRunState,
  LiveActivity,
  LoginEnd,
  ModelSwitch,
  RecapState,
  RetryLive,
  RunView,
  TurnOutcome,
  TurnState,
} from '../lib/chat-types';
import { formatBytes, formatClock, formatCount } from '../lib/format';
import { githubCallOf } from '../lib/github-tools';
import { draftOf, gmailCallOf } from '../lib/gmail-tools';
import { type RowWords, rowWords } from '../lib/helper-words';
import { imessageCallOf, imessageDraftOf } from '../lib/imessage-tools';
import { type LoginLine, loginThread } from '../lib/login-tools';
import { parseModelDisplay } from '../lib/model-display';
import { hostStartWords, pdfNames, pdfRunName, pdfUnread } from '../lib/pdf-run';
import {
  type AllowedMark,
  allowedWord,
  type DeniedMark,
  neverNoteWords,
  placeMarks,
  subagentAllowedText,
  subagentDeniedText,
} from '../lib/permission-text';
import { idleRefusals, personalCallOf } from '../lib/personal/tools';
import { countWords, runCounts, type RunsAt, runsAt, startedPdfs } from '../lib/run-view';
import { wakeTitle } from '../lib/sessions';
import { leaveEnd } from '../lib/stick-to-bottom';
import type { TranscriptEntry, TurnMetric } from '../lib/types';
import type { UiEntries, UiEntryState } from '../lib/ui-store';
import {
  appRefused,
  conversationHosts,
  matchCitations,
  providerName,
  isWebDeniedNote,
  notAllowedCalls,
  refusedCall,
  splitAnswerSources,
  turnSources,
  webCallOf,
  type Refusal,
} from '../lib/web-tools';
import { visibleText, workCallOf, type WorkflowForm, workflowFormOf } from '../lib/work-tools';
import { useScrollRoot } from '../shell/scroll-root';
import { AgentControls, type AgentHandlers } from './arc-x/agent-controls/agent-controls';
import { AgentList } from './arc-x/agent-list/agent-list';
import { AgentRow } from './arc-x/agent-row/agent-row';
import { AttachmentStrip, sentChips } from './arc-x/attachment-strip/attachment-strip';
import { ButtonLink } from './arc-x/button-link/button-link';
import { ChatMarkdown, type LinkRule } from './arc-x/chat-markdown/chat-markdown';
import { Disclosure } from './arc-x/disclosure/disclosure';
import { EventRow, RuleLabel } from './arc-x/event-row/event-row';
import type { UiAct } from './arc-x/gen-ui/gen-ui-block';
import { GoalRow } from './arc-x/goal-strip/goal-strip';
import { LoadCard } from './arc-x/load-card/load-card';
import { MessageActions } from './arc-x/message-actions/message-actions';
import { Message } from './arc-x/message/message';
import { useStaticMotion } from './arc-x/motion/use-static-motion';
import { NoticeLine, NoticeMore } from './arc-x/notice-line/notice-line';
import { PictureScope, ThreadPictures } from './arc-x/picture-strip/picture-strip';
import { Placeholder } from './arc-x/placeholder/placeholder';
import { PlanList } from './arc-x/plan-list/plan-list';
import { ReasoningBlock } from './arc-x/reasoning-block/reasoning-block';
import { RowLookContext } from './arc-x/row-look';
import { SourceList, type SourceItem } from './arc-x/source-list/source-list';
import { Meter } from './arc-x/split-bar/split-bar';
import { ToolCall, ToolCallGroup } from './arc-x/tool-call/tool-call';
import { TurnFooter } from './arc-x/turn-footer/turn-footer';
import { WaitLine } from './arc-x/wait-line/wait-line';
import { Alert } from './arc/alert/alert';
import { Button } from './arc/button/button';
import { CopyButton } from './arc/copy-button/copy-button';
import { ExpandableText } from './arc/expandable-text/expandable-text';
import { HelperMarkLists, MarkLine } from './chat-permission-marks';
import { MessageText, SENT_TEXT_STYLE } from './command-text';
import { CompactionMark } from './compaction-mark';
import { GithubText } from './github-text';
import { GithubActivityRow } from './github-thread';
import { GmailActivityRow, GmailDraftCard, GmailDraftsContext, useThreadDrafts } from './gmail-thread';
import { RecapRow } from './history-mark';
import {
  IMessageActivityRow,
  IMessageDraftCard,
  IMessageDraftsContext,
  useIMessageThreadDrafts,
} from './imessage-thread';
import { NoteRow } from './note-row';
import { NoticeRow } from './notice-row';
import { PdfUnreadRow } from './pdf-unread-row';
import { AboutLine } from './personal/about-line';
import { PersonalRow } from './personal/personal-row';
import { ThreadProposal } from './personal/proposal-card';
import { madeRecord, proposalOf } from './personal/proposals';
import { PlanModeLine } from './plan-mode-line';
import { RuleRow } from './rule-row';
import { type HelperMarks, RunBlock } from './run-block';
import { RunEndRow } from './run-end-row';
import {
  BrowserRow,
  durationOf,
  GenericRow,
  groupTime,
  LoginRow,
  pictureReadOf,
  PicturesBelowContext,
  TaskLiveContext,
  type TaskLiveSource,
  ThreadConversationContext,
  toolMark,
  toolStatus,
  WebRow,
  WORKFLOW_MARK,
  WorkRow,
} from './tool-rows';
import { freshOffset } from './transcript';
import { UnloadButton, type UnloadControl } from './unload-button';
import { useNow, WaitClock } from './wait-clock';

export { WebRow } from './tool-rows';

/** What a turn's action asks the page to do. `text` is the message to send. */
export type TurnAction =
  | { kind: 'send-again'; text: string }
  | { kind: 'continue'; text: string }
  | { kind: 'update-agent' }
  | { kind: 'pick-model' }
  /** A Button, an Option or Fix of a generated view: its message, sent or queued. */
  | { kind: 'ui'; text: string; event: UiEvent };

export interface ChatThreadProps {
  /** The open conversation: outcomes this thread saw end belong to it alone. */
  conversationId?: string | null;
  /** The conversation that owns Peek's agent tab (defaults to `conversationId`; a helper view passes its parent). */
  tabConversationId?: string | null;
  mode: ChatMode;
  entries: readonly TranscriptEntry[];
  turns: readonly TurnMetric[];
  /** The running turn, or null. */
  turn: TurnState | null;
  /** How the last turn of this stream ended (`ConversationState.lastEnd`). */
  lastEnd: ConversationState['lastEnd'];
  /** The create call is in flight: the pending row says "Starting…". */
  creating?: boolean;
  /**
   * For the pending row's engine words and the engine note under the last end line; `appEnds` for the line of a turn
   * that a Control Panel restart stopped.
   */
  host?:
    | (Pick<ChatHostState, 'inference' | 'loading' | 'resident' | 'answers'> &
        Partial<Pick<ChatHostState, 'appEnds' | 'requests'>>)
    | null;
  /** Size on disk of a model, null when unknown: the load card prints it. */
  modelSize?: (modelId: string) => number | null;
  /** The Unload action of the engine note, for the conversation's model. None: the note has no button. */
  unload?: UnloadControl;
  /** Arrival time of the last stream event: the thinking clock and the quiet rule follow it. */
  asOfMs?: number;
  /** The conversation's model: the stats tooltip, the load card and the engine note. */
  model?: string | null;
  transcriptError?: string | null;
  /** Where "Inspect" goes from the transcript error. */
  inspectHref?: string;
  onTurnAction?: (action: TurnAction) => void;
  /** The generated UI's trees by entry: the answers draw their views. Only the Chat thread passes them. */
  ui?: UiEntries;
  uiAct?: UiAct;
  /** The message text whose files the page still holds for this conversation: Send again sends them with it. */
  keptFor?: string | null;
  /** Why the turn actions are off now (the engine is stopped). */
  actionDisabledReason?: string;
  /** False hides the "Update the agent" turn action when in-app installation is unavailable. */
  canInstallAgent?: boolean;
  /** One status sentence for the page's polite live region. */
  onStatus?: (sentence: string) => void;
  /** The message column: `useStickToBottom` follows its size. */
  contentRef?: (node: HTMLElement | null) => void;
  /** Work: the conversation's folder; paths inside it read relative. */
  folder?: string | null;
  /** Work: the temp folder Auto covers, as people type it; named on the calls and marks that used it. */
  tempRoot?: string | null;
  /** The open request of the agent, drawn after the newest entry (the tool row it waits on). */
  card?: ReactNode;
  /** A request of the agent is open: the turn waits for the person, so no wait line shows. */
  asking?: boolean;
  /** Work: the tool call ids whose request is open now; their rows open by themselves (pass one Set while it holds the same ids). */
  askCalls?: ReadonlySet<string>;
  /** Work: the permission marks of the conversation, oldest first. */
  marks?: readonly PermissionMark[];
  /** The sign-in fills 1Password refused with its SDK switch off (`ConversationState.loginEnds`). */
  loginEnds?: readonly LoginEnd[];
  /** The agent compacts the conversation now: its line takes the place of the wait line. */
  compaction?: CompactionState | null;
  /** The agent waits on a batch of hooks: its line shows at the thread end once the batch is 1 s old. */
  hookRun?: HookRunState | null;
  /** A recap the user asked for is being written: its line shows at the thread end while no answer runs. */
  recap?: RecapState | null;
  /** The running answer's last retry episode (`ConversationState.retry`): an open one is the retry line at the end. */
  retry?: RetryLive | null;
  /** Work: the host's runs; a run block whose run is not live there reads "Ended early". */
  runs?: readonly RunView[];
  /** Work: the open requests of the conversation's agents (run agents and subagents), oldest first. */
  agentAsks?: readonly AgentAsk[];
  /** Work: Stop run; rejects with the reason to show. */
  onStopRun?: (runId: string) => Promise<void>;
  /** Work: what an agent's buttons and its row do (Stop, Review, its Agent view); absent: rows link to Sessions. */
  agentHandlers?: AgentHandlers;
  /** Work: the agent whose view is open (any attempt's id): its row reads in accent ink. */
  openAgent?: string | null;
  /** Work: the view asked this row to open its permission lists. */
  agentMarksOpen?: AgentMarksOpen | null;
  /** Work: the host's live facts (agent progress). */
  live?: LiveActivity;
  /** Work, while the conversation's model sees images: Read it now of a PDF sent to the PDF tool. */
  onReadPdf?: (id: string) => Promise<void>;
  /**
   * Set to the thread's jump: it mounts the turn of entry `at` first (older turns wait behind a button), scrolls to it
   * and flashes it; a run's block opens and its head takes focus.
   */
  jumpRef?: { current: ((at: number) => void) | null };
  /**
   * The conversation is loaded in a running agent process. False: a helper with no end died with the process and reads
   * "not finished". Default true.
   */
  agentLive?: boolean;
  /** Rewind to here on each sent message; none: the message has Copy only. */
  rewind?: MessageRewind;
  /** The first line of the thread, above every message (a fork's origin). */
  top?: ReactNode;
  /** Work: removes a never-allow rule (the "Your rule" row); rejects when it was not removed. */
  onRemoveRule?: (ruleId: string, words: string) => Promise<void>;
  /** False skips the fallback "This answer did not finish." outcome on turns without a stored `turn-end`. Default true. */
  reportUnfinished?: boolean;
  /** True renders Gmail draft calls as read-only tool rows instead of interactive Send/Discard cards (e.g. copied retries). */
  readOnlyDrafts?: boolean;
  /** Personal: what stands before the turn that holds an entry (a day line, cards), by the entry's index. Keep one Map. */
  inserts?: ReadonlyMap<number, ReactNode>;
  /** Personal: what stands under the newest turn and its wait line. */
  after?: ReactNode;
  /** Personal: what a message answers, by its entry's index: a line above its bubble. Keep one Map. */
  about?: ReadonlyMap<number, string>;
  /** Every turn is mounted, with no button for the earlier ones. */
  isWhole?: boolean;
}

/**
 * The `⋯` of a sent message: Rewind to here, and Fork with this answer when `onFork` is given (both have the same walls,
 * so one `off`). Keep one object while its fields stay the same.
 */
export interface MessageRewind {
  /** Why it is off now (the row stays focusable and reads it); null when it may run. */
  off: string | null;
  /** Why Rewind to the message at entry `at` alone is off (a goal began after it), or null. */
  offAt?: (at: number) => string | null;
  /** The message at entry `at` (its index in the conversation's entries); `from`: the `⋯` button. */
  onRewind: (at: number, from: HTMLElement | null) => void;
  /** Fork with the answer of the message at entry `at`. */
  onFork?: (at: number) => void;
}

interface ThreadRuns {
  runs: readonly RunView[];
  onStop: ((runId: string) => Promise<void>) | undefined;
  live: LiveActivity | undefined;
  agentLive: boolean;
  /** The polite region. */
  announce: ((sentence: string) => void) | undefined;
  /** The engine's requests now: a PDF reader's row reads its own. */
  requests: readonly EngineRequest[];
}

const NO_RUNS: ThreadRuns = {
  runs: [],
  onStop: undefined,
  live: undefined,
  agentLive: true,
  announce: undefined,
  requests: [],
};

/**
 * The PDF tool in the thread: the names of the PDFs messages sent to it, the ids its runs read, whether an answer runs
 * now, and Read it now (Work, while the model sees images).
 */
interface ThreadPdf {
  names: ReadonlyMap<string, string>;
  started: ReadonlySet<string>;
  running: boolean;
  session: string | null;
  onRead: ((id: string) => Promise<void>) | undefined;
}

const PdfContext = createContext<ThreadPdf>({
  names: new Map(),
  started: new Set(),
  running: false,
  session: null,
  onRead: undefined,
});

/**
 * The live facts every agent row reads (progress, stopping, messages, stopped by you), its asks and its buttons; the
 * agent whose view is open, and the row whose permission lists the view asked to open (`tick` moves each time).
 */
interface ThreadAgents {
  live: LiveActivity | undefined;
  asks: readonly AgentAsk[];
  handlers: AgentHandlers | undefined;
  openId: string | null;
  marksOpen: AgentMarksOpen | null;
}

/** The view's permission counts asked the row of `id` (any attempt) to open its lists. */
export interface AgentMarksOpen {
  id: string;
  tick: number;
}

const NO_AGENTS: ThreadAgents = { live: undefined, asks: [], handlers: undefined, openId: null, marksOpen: null };

/** Work: the never-allow rules the marks name and still hold, by their words, and how to remove one. */
interface ThreadRules {
  ids: ReadonlyMap<string, string>;
  onRemove: ((ruleId: string, words: string) => Promise<void>) | undefined;
}

const RulesContext = createContext<ThreadRules>({ ids: new Map(), onRemove: undefined });

/** The rule's words to its id, from the rule marks whose rule is still kept; the newest mark wins. */
function ruleIds(marks: readonly PermissionMark[] | undefined): ReadonlyMap<string, string> {
  const ids = new Map<string, string>();
  for (const mark of marks ?? []) {
    if (mark.kind === 'denied' && mark.ruleId !== undefined && typeof mark.words === 'string') {
      ids.set(mark.words, mark.ruleId);
    }
  }
  return ids;
}

/** The "Your rule" row of a call a never-allow rule denied; Remove rule while the rule is kept. */
function ThreadRuleRow({ words, ts }: { words: string; ts?: number }): ReactElement {
  const { ids, onRemove } = useContext(RulesContext);
  const [removing, setRemoving] = useState(false);
  const id = ids.get(words);
  const remove =
    id === undefined || onRemove === undefined
      ? undefined
      : () => {
          if (removing) return;
          setRemoving(true);
          onRemove(id, words).then(
            () => setRemoving(false),
            () => setRemoving(false),
          );
        };
  return <RuleRow words={words} ts={ts} onRemove={remove} removing={removing} />;
}

/** The host's wake reports by wake `ts` (live only); read by the wake rows alone. */
const WakeReportsContext = createContext<ReadonlyMap<number, readonly WakeTask[]>>(new Map());
/**
 * Read by each run block, agent row and tool row whose task may still run, so a finished turn does not re-render when
 * a run's host state or an agent's progress changes.
 */
const RunsContext = createContext<ThreadRuns>(NO_RUNS);
/** Read by every agent row and run block: an agent's live state reaches a finished turn only through it. */
const AgentsContext = createContext<ThreadAgents>(NO_AGENTS);
/** The agents of each run, by run id ({@link runAgents}); read by the run blocks alone. */
const RunHelpersContext = createContext<ReadonlyMap<string, readonly AgentRowData[]>>(new Map());
/** The Task subagents' rows, by child id ({@link subagentRows}); read by their rows alone. */
const SubagentRowsContext = createContext<ReadonlyMap<string, AgentRowData>>(new Map());
const NO_RUNS_AT: RunsAt = { runs: new Map(), blocks: new Map(), dataOnly: new Map(), names: new Map() };
/** Where each run's block stands and what it reads ({@link runsAt}). */
const RunsAtContext = createContext<RunsAt>(NO_RUNS_AT);
const NO_LOGIN_ENDS: readonly LoginEnd[] = [];
/** The conversation's sign-in fills refused with 1Password's SDK switch off; read by each turn's sign-in lines. */
const LoginEndsContext = createContext<readonly LoginEnd[]>(NO_LOGIN_ENDS);

interface ThreadJump {
  to: ((at: number) => void) | undefined;
  /** The last jump: a block drawn at `at` opens and focuses its head when `tick` moves. */
  target: { at: number; tick: number } | null;
}

const JumpContext = createContext<ThreadJump>({ to: undefined, target: null });

const NO_ABOUT: ReadonlyMap<number, string> = new Map();
/** What the messages of the user answer; read by their rows alone. */
const AboutContext = createContext(NO_ABOUT);

/**
 * Marks the card of entry `at` (its index in the conversation's entries) for the activity rail's jump. It draws no box
 * of its own.
 */
function EntryAnchor({ at, children }: { at: number; children: ReactNode }): ReactElement {
  return (
    <div data-entry-at={at} className="contents">
      {children}
    </div>
  );
}

/** The permission marks of a row's attempts, from its turn's marks. */
function marksOfRow(marks: TurnMarks | undefined): ((row: AgentRowData) => HelperMarks) | undefined {
  return marks === undefined
    ? undefined
    : (row) => ({
        allowed: row.at.flatMap((at) => marks.subagent.get(at) ?? []),
        denied: row.at.flatMap((at) => marks.deniedSubagent.get(at) ?? []),
      });
}

/** A run's block in the thread: everything that changes while it runs comes through context. */
function ThreadRunBlock(props: {
  runId: string;
  marks: TurnMarks | undefined;
  /** The words of the mark a mode left on its launch call. */
  launchMark: string | null;
  temp: string | null;
}): ReactElement | null {
  const { runId } = props;
  const { runs, onStop, agentLive, announce, requests } = useContext(RunsContext);
  const { live, asks, handlers, openId, marksOpen } = useContext(AgentsContext);
  const facts = useContext(RunsAtContext).runs.get(runId);
  const agents = useContext(RunHelpersContext).get(runId) ?? [];
  const jump = useContext(JumpContext);
  if (facts === undefined) return null;
  const view = runs.find((run) => run.runId === runId);
  const name = facts.entry?.name ?? null;
  const target = jump.target;
  const focusTick = target !== null && (target.at === facts.place.at || target.at === facts.entryAt) ? target.tick : 0;
  return (
    <RunBlock
      runId={runId}
      entry={facts.entry}
      agents={agents}
      live
      view={view}
      sessionLive={agentLive}
      by={view !== undefined ? view.by : facts.by}
      wakes={facts.wakes}
      resultAt={facts.resultAt}
      onJump={jump.to}
      launch={facts.launch}
      launchMark={props.launchMark}
      asks={name === null ? [] : asks.filter((ask) => ask.run === name)}
      progress={live?.helpers}
      onStop={onStop === undefined ? undefined : () => onStop(runId)}
      agentControls={handlers === undefined ? undefined : { live, handlers, openId, marksOpen }}
      marksOf={marksOfRow(props.marks)}
      temp={props.temp}
      onStatus={announce}
      focusTick={focusTick}
      pdf={facts.pdf}
      requests={requests}
    />
  );
}

/** The end row of a run's wake, with its link back to the run's block. */
function ThreadRunEndRow({ entry }: { entry: Entry<'wake'> }): ReactElement | null {
  const runsAtNow = useContext(RunsAtContext);
  const jump = useContext(JumpContext);
  const runId = entry.workflow?.runId;
  const facts = runId === undefined ? undefined : runsAtNow.runs.get(runId);
  const pdf = facts?.pdf ?? null;
  return (
    <RunEndRow
      entry={entry}
      runAt={facts?.place.at ?? null}
      onJump={jump.to}
      {...(pdf === null ? {} : { name: pdfRunName(pdf) })}
    />
  );
}

/** The main agent's `workflow` call that is no launch: a check, a launch that did not start, a pause, stop or resume. */
function WorkflowToolRow({ entry, form }: { entry: Entry<'tool'>; form: Exclude<WorkflowForm, { form: 'block' }> }) {
  const runsAtNow = useContext(RunsAtContext);
  const jump = useContext(JumpContext);
  const icon = WORKFLOW_MARK;
  if (form.kind === 'control') {
    const place = form.runId === null ? undefined : runsAtNow.runs.get(form.runId)?.place;
    return (
      <EventRow
        icon={icon}
        label={form.title}
        text=""
        action={
          place !== undefined && jump.to !== undefined ? (
            <Button type="button" size="sm" variant="ghost" onClick={() => jump.to?.(place.at)}>
              {CHAT.run.links.showRun}
            </Button>
          ) : undefined
        }
        ts={entry.ts}
      />
    );
  }
  return (
    <ToolCall
      name={form.title}
      nameStyle="word"
      icon={icon}
      status={form.kind === 'checked' ? 'done' : 'failed'}
      detail={form.kind === 'checked' ? undefined : (form.error ?? undefined)}
      durationMs={durationOf(entry)}
      ts={entry.ts}
      input={entry.input}
      output={entry.output}
      truncated={entry.truncated}
      defaultOpen={false}
    />
  );
}

type Entry<K extends TranscriptEntry['kind']> = Extract<TranscriptEntry, { kind: K }>;

/** Turns mounted at once; older ones wait behind a button. */
export const MOUNTED_TURNS = 40;
/** How long a jump's target keeps its flash. */
const ENTRY_FLASH_MS = 1_200;

/** The first box a jump can scroll to inside an anchor (anchors draw no box of their own), else above it. */
function entryBox(target: Element | null): Element | null {
  let box: Element | null = target;
  while (box !== null && box.getClientRects().length === 0) box = box.firstElementChild;
  if (box !== null) return box;
  box = target?.parentElement ?? null;
  while (box !== null && box.getClientRects().length === 0) box = box.parentElement;
  return box;
}
/** The newest turns that always render; older ones may skip painting while off screen. */
const ALWAYS_PAINTED = 2;
const QUIET_MS = 3_000;
const OFFSCREEN = { contentVisibility: 'auto', containIntrinsicSize: 'auto 160px' } as const;

/**
 * A run's agents are drawn in its block, and a `workflow` entry whose block stands at its launch call is data only. A
 * run that only spawn lines name draws its block at the first of them.
 */
function isDrawn(entry: TranscriptEntry, at: number, mode: ChatMode, places: RunsAt): boolean {
  if (entry.kind === 'subagent') return entry.run === undefined || places.blocks.get(at) === entry.run;
  if (entry.kind === 'workflow') return !places.dataOnly.has(at);
  // The note of a web or browser call the user did not allow: its row says so.
  if (entry.kind === 'user' && entry.note === true && (isWebDeniedNote(entry.text) || isBrowserDeniedNote(entry.text)))
    return false;
  return !(mode !== 'work' && entry.kind === 'tool' && entry.name === 'search_tool');
}

interface TaskRowView {
  row: AgentRowData;
  words: RowWords;
  to: string | undefined;
  /** Work: the row opens its Agent view. */
  onOpen: ((opener: HTMLElement) => void) | undefined;
  open: boolean;
  /** Its permission lists open: the tick of the view's ask. */
  marksTick: number;
  kind: string;
  /** It runs in the agent process now. */
  running: boolean;
  /** Its buttons, with what they do; null on a thread with no handlers. */
  controls: ReactNode;
}

/** What a Task subagent's row reads now: the same row as a workflow agent's, with its kind on the second line. */
function taskRowView(
  entry: Entry<'subagent'>,
  row: AgentRowData,
  runs: ThreadRuns,
  agents: ThreadAgents,
  now: number,
): TaskRowView {
  const ended = entry.endTs !== undefined;
  const running = !ended && runs.agentLive;
  const progress = running ? progressOf(agents.live, entry.childId) : null;
  const held = agentLiveOf(agents.live, row);
  const ask = agents.asks.find((item) => item.run === null && row.attempts.includes(item.child)) ?? null;
  const state = agentState(row, { live: runs.agentLive, now });
  const words = rowWords(state, {
    progress,
    now,
    ask: ask === null ? null : { title: ask.title, since: ask.openedAt },
    stopping: held?.stopping === true,
    stoppedByYou: stoppedByYou(agents.live, row),
  });
  const opens = transcriptOpens(entry.exists, progress, ended ? entry : undefined);
  const handlers = agents.handlers;
  const buttons = agentButtons({ workflow: false, state: state.state, held, askId: ask?.id ?? null });
  const target = { id: row.childId, title: row.label };
  return {
    row,
    words,
    to: opens ? transcriptPath(entry.childId) : undefined,
    onOpen: handlers === undefined ? undefined : (opener) => handlers.onOpen(target, opener, false),
    open: agents.openId !== null && row.attempts.includes(agents.openId),
    marksTick: agents.marksOpen !== null && row.attempts.includes(agents.marksOpen.id) ? agents.marksOpen.tick : 0,
    kind: entry.type !== '' ? `${CHAT.subagent.label} · ${entry.type}` : CHAT.subagent.label,
    running,
    controls:
      handlers === undefined || !anyButton(buttons) ? null : (
        <AgentControls
          id={row.childId}
          label={row.label}
          workflow={false}
          buttons={buttons}
          onStop={() => handlers.onStop(target)}
          onReview={handlers.onReview}
          onMessage={(opener) => handlers.onOpen(target, opener, true)}
        />
      ),
  };
}

/**
 * A subagent's row; with calls a mode allowed for it or the user denied with a note, their counts on its second line
 * and their lines in closed disclosures under it.
 */
function TaskAgentRow(props: {
  view: TaskRowView;
  marks: readonly AllowedMark[] | undefined;
  denied: readonly DeniedMark[] | undefined;
  temp: string | null;
  pulse: boolean;
  ts?: number;
}): ReactElement {
  const { view } = props;
  const allowed = props.marks !== undefined && props.marks.length > 0 ? props.marks : null;
  const denied = props.denied !== undefined && props.denied.length > 0 ? props.denied : null;
  const more: string[] = [];
  if (allowed !== null) more.push(subagentAllowedText(allowed));
  if (denied !== null) more.push(subagentDeniedText(denied.length));
  return (
    <AgentRow
      id={view.row.childId}
      label={view.row.label}
      words={view.words}
      kind={view.kind}
      {...(view.onOpen !== undefined ? { onOpen: view.onOpen, open: view.open } : { to: view.to })}
      openLabel={fill(CHAT.agent.open, { label: view.row.label })}
      pulse={props.pulse && view.running}
      more={more}
      ts={props.ts}
      controls={view.controls}
    >
      {allowed !== null || denied !== null ? (
        <HelperMarkLists allowed={allowed} denied={denied} temp={props.temp} openTick={view.marksTick} />
      ) : null}
    </AgentRow>
  );
}

function ThreadSubagentRow(props: {
  entry: Entry<'subagent'>;
  marks: readonly AllowedMark[] | undefined;
  denied: readonly DeniedMark[] | undefined;
  temp: string | null;
}): ReactElement | null {
  const runs = useContext(RunsContext);
  const agents = useContext(AgentsContext);
  const row = useContext(SubagentRowsContext).get(props.entry.childId);
  const now = useNow(props.entry.endTs === undefined && runs.agentLive);
  if (row === undefined) return null;
  return (
    <TaskAgentRow
      view={taskRowView(props.entry, row, runs, agents, now)}
      marks={props.marks}
      denied={props.denied}
      temp={props.temp}
      pulse
      ts={props.entry.ts}
    />
  );
}

/** Task subagents this many in a row of one turn share one list. */
const SUBAGENT_LIST_FROM = 4;

/** Four or more subagents in a row: one list under `Subagents (8) · 3 running`. */
function ThreadSubagentList(props: {
  items: ReadonlyArray<{ entry: Entry<'subagent'>; at: number }>;
  marks: TurnMarks | undefined;
  temp: string | null;
}): ReactElement {
  const runs = useContext(RunsContext);
  const agents = useContext(AgentsContext);
  const rows = useContext(SubagentRowsContext);
  const now = useNow(runs.agentLive && props.items.some(({ entry }) => entry.endTs === undefined));
  const views: Array<{ view: TaskRowView; at: number }> = [];
  for (const { entry, at } of props.items) {
    const row = rows.get(entry.childId);
    if (row !== undefined) views.push({ view: taskRowView(entry, row, runs, agents, now), at });
  }
  const running = views.filter(({ view }) => view.running).length;
  const title = fill(CHAT.run.groups.subagents, { n: formatCount(views.length) });
  return (
    <AgentList
      label={title}
      groups={[
        {
          key: 'subagents',
          title,
          mode: 'open',
          note: running > 0 ? countWords({ ...runCounts([]), running }).join(' · ') : undefined,
          rows: views.map(({ view, at }) => ({
            id: view.row.childId,
            node: (
              <EntryAnchor at={at}>
                <TaskAgentRow
                  view={view}
                  marks={props.marks?.subagent.get(at)}
                  denied={props.marks?.deniedSubagent.get(at)}
                  temp={props.temp}
                  pulse={false}
                />
              </EntryAnchor>
            ),
          })),
        },
      ]}
    />
  );
}

/** A turn the agent started by itself: what woke it, with the monitors the host saw report before it. */
function WakeRow({ entry }: { entry: Entry<'wake'> }): ReactElement {
  const reports = useContext(WakeReportsContext);
  return (
    <EventRow
      icon={<BellRing size={14} strokeWidth={1.75} />}
      label="No prompt typed"
      text={wakeTitle(entry, wakeReportOf(entry, reports))}
      ts={entry.ts}
    />
  );
}

interface TurnViewProps {
  turn: ThreadTurn;
  mode: ChatMode;
  links: LinkRule;
  /** This turn runs now. */
  running: boolean;
  /** The running turn's newest thought or text still streams; false while the wait line stands for the turn. */
  tailLive: boolean;
  isLast: boolean;
  outcome: OutcomeLine | null;
  /** The live outcome of this turn when it is the last one and ended: its refused call says why. */
  endOutcome: TurnOutcome | undefined;
  /** This page saw the turn end by a Stop: a message sent into it may not have been read. */
  stopped: boolean;
  asOfMs: number | undefined;
  model: string | null;
  folder: string | null;
  tempRoot: string | null;
  offscreen: boolean;
  /** Entries from this index on arrived live: a user message among them rises in. */
  liveFrom: number;
  shownText: Map<number, string>;
  actionDisabledReason: string | undefined;
  canInstallAgent: boolean;
  onTurnAction: ((action: TurnAction) => void) | undefined;
  ui: UiEntries | undefined;
  uiAct: UiAct | undefined;
  keptFor: string | null;
  unload: UnloadControl | undefined;
  turnMarks: TurnMarks | undefined;
  /** The indices of this turn's `model` entries that draw ({@link shownSwitches}). */
  switches: readonly number[] | undefined;
  /** Work: the calls of this turn whose request is open now. */
  askCalls: ReadonlySet<string> | undefined;
  rewind: MessageRewind | undefined;
  readOnlyDrafts: boolean;
}

/**
 * The permission marks of one turn: lines before an entry (by its index in the conversation), allowed tool rows, and
 * the allowed calls of a subagent (by the index of its entry).
 */
interface TurnMarks {
  before: Map<number, PermissionMark[]>;
  allowed: Map<string, AllowedMark>;
  subagent: Map<number, AllowedMark[]>;
  /** Tool rows denied with a note, by tool call id; a subagent's calls denied with a note, by its entry's index. */
  denied: Map<string, DeniedMark>;
  deniedSubagent: Map<number, DeniedMark[]>;
  /** Changes when anything drawn from these marks changes. */
  key: string;
}

function markKey(mark: PermissionMark): string {
  if (mark.kind === 'denied') {
    const words = typeof mark.words === 'string' ? mark.words : '';
    return `d${mark.at}:${mark.toolCallId}:${mark.card === null ? 0 : 1}:${mark.by}:${words}`;
  }
  if (mark.kind === 'mcp') return `m${mark.at}:${mark.mode}:${mark.outcome}`;
  return mark.kind === 'allowed'
    ? `a${mark.at}:${mark.mode}:${mark.toolCallId}:${mark.card === null ? 0 : 1}:${mark.temp === true ? 1 : 0}`
    : `${mark.kind}${mark.at}`;
}

function sameEntries(a: readonly TranscriptEntry[], b: readonly TranscriptEntry[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
  return true;
}

/** The views of the turn's own entries are the same objects. */
function sameUi(prev: TurnViewProps, next: TurnViewProps): boolean {
  if (prev.ui === next.ui) return true;
  const end = next.turn.start + next.turn.entries.length;
  for (let at = next.turn.start; at < end; at += 1) if (prev.ui?.get(at) !== next.ui?.get(at)) return false;
  return true;
}

/** A finished turn re-renders only when its own entries, end or outcome change. */
function sameTurn(prev: TurnViewProps, next: TurnViewProps): boolean {
  if (next.running || prev.running) return false;
  return (
    (prev.turn === next.turn ||
      (prev.turn.start === next.turn.start &&
        sameEntries(prev.turn.entries, next.turn.entries) &&
        prev.turn.end === next.turn.end &&
        prev.turn.metric === next.turn.metric)) &&
    prev.isLast === next.isLast &&
    prev.outcome?.text === next.outcome?.text &&
    prev.outcome?.detail === next.outcome?.detail &&
    prev.outcome?.action === next.outcome?.action &&
    prev.outcome?.note?.text === next.outcome?.note?.text &&
    prev.outcome?.note?.action === next.outcome?.note?.action &&
    prev.unload === next.unload &&
    prev.endOutcome === next.endOutcome &&
    prev.stopped === next.stopped &&
    prev.links === next.links &&
    prev.mode === next.mode &&
    prev.folder === next.folder &&
    prev.tempRoot === next.tempRoot &&
    prev.offscreen === next.offscreen &&
    prev.liveFrom === next.liveFrom &&
    prev.actionDisabledReason === next.actionDisabledReason &&
    prev.canInstallAgent === next.canInstallAgent &&
    prev.onTurnAction === next.onTurnAction &&
    prev.uiAct === next.uiAct &&
    sameUi(prev, next) &&
    prev.keptFor === next.keptFor &&
    prev.turnMarks?.key === next.turnMarks?.key &&
    (prev.switches ?? []).join() === (next.switches ?? []).join() &&
    prev.askCalls === next.askCalls &&
    prev.rewind === next.rewind
  );
}

/** Under a message sent into a running answer: when it went, or that a Stop may have dropped it unread. */
function steerCaption(ts: number, stopped: boolean): string {
  if (stopped) return CHAT.queue.steerUnread;
  return ts > 0 ? `${CHAT.queue.steered} · ${formatClock(ts)}` : CHAT.queue.steered;
}

/** The turn's prompt was sent with files or pictures. */
function turnHasFiles(turn: ThreadTurn): boolean {
  const user = turn.entries.find((entry) => entry.kind === 'user');
  return user?.kind === 'user' && user.attachments !== undefined && user.attachments.length > 0;
}

/** Placing marks again makes new lists of the same marks: a mark draws the same while its key does. */
function sameMark(a: PermissionMark | undefined, b: PermissionMark | undefined): boolean {
  return a === b || (a !== undefined && b !== undefined && markKey(a) === markKey(b));
}

function sameMarkList(a: readonly PermissionMark[] | undefined, b: readonly PermissionMark[] | undefined): boolean {
  if (a === b) return true;
  if (a === undefined || b === undefined || a.length !== b.length) return false;
  return a.every((mark, n) => sameMark(mark, b[n]));
}

/*
 * The rows of a turn. A running turn renders on each stream event, so each row is a memo whose props are its entry and
 * values that keep their identity; anything a row reads that is not in its props must come through a context.
 */

const MarkRow = memo(MarkLine, (a, b) => a.temp === b.temp && sameMark(a.mark, b.mark));

/** A mark drawn as an event row (an allowed or denied call with no row here, an MCP request), not as a rule. */
function isRowMark(mark: PermissionMark): boolean {
  return mark.kind === 'allowed' || mark.kind === 'denied' || mark.kind === 'mcp';
}

interface ToolRowProps {
  entry: Entry<'tool'>;
  /** Its index in the conversation's entries. */
  at: number;
  mode: ChatMode;
  /** Its turn runs now. */
  live: boolean;
  folder: string | null;
  tempRoot: string | null;
  /** Why the app refused this call: the call that ended the turn, or one that a rule of Personal stopped. Else null. */
  refusal: Refusal | null;
  /** The user did not allow this web or browser call on its card. */
  notAllowed: boolean;
  /** The last browser call of its turn. */
  lastBrowser: boolean;
  allowed: AllowedMark | undefined;
  denied: DeniedMark | undefined;
  /** The call's request is open now. */
  asking: boolean;
  /** The runs' names ({@link RunsAt}). */
  names: ReadonlyMap<string, string>;
  /** A sign-in call: its line ({@link loginThread}). */
  login: LoginLine | null;
}

function sameLogin(a: LoginLine | null, b: LoginLine | null): boolean {
  return (
    a === b ||
    (a !== null &&
      b !== null &&
      a.kind === b.kind &&
      a.text === b.text &&
      a.status === b.status &&
      a.linkOff === b.linkOff)
  );
}

function sameToolRow(a: ToolRowProps, b: ToolRowProps): boolean {
  return (
    a.entry === b.entry &&
    sameLogin(a.login, b.login) &&
    a.at === b.at &&
    a.mode === b.mode &&
    a.live === b.live &&
    a.folder === b.folder &&
    a.tempRoot === b.tempRoot &&
    a.refusal === b.refusal &&
    a.notAllowed === b.notAllowed &&
    a.lastBrowser === b.lastBrowser &&
    a.asking === b.asking &&
    a.names === b.names &&
    sameMark(a.allowed, b.allowed) &&
    sameMark(a.denied, b.denied)
  );
}

const ToolRow = memo(function ToolRow(props: ToolRowProps): ReactElement {
  const { entry, at, mode, refusal, folder, names } = props;
  const personal = personalCallOf(entry);
  const gmail = useMemo(() => gmailCallOf(entry), [entry]);
  const imessage = useMemo(() => imessageCallOf(entry), [entry]);
  const github = useMemo(() => githubCallOf(entry), [entry]);
  const browser = useMemo(() => browserCallOf(entry), [entry]);
  const web = useMemo(() => webCallOf(entry), [entry]);
  const work = useMemo(() => (mode === 'work' ? workCallOf(entry, folder) : null), [mode, entry, folder]);
  const form = useMemo(
    () => (mode === 'work' && refusal === null ? workflowFormOf(entry, names) : null),
    [mode, refusal, entry, names],
  );
  if (form !== null && form.form === 'row')
    return (
      <EntryAnchor at={at}>
        <WorkflowToolRow entry={entry} form={form} />
      </EntryAnchor>
    );
  if (props.login !== null)
    return (
      <EntryAnchor at={at}>
        <LoginRow entry={entry} line={props.login} live={props.live} />
      </EntryAnchor>
    );
  if (personal !== null)
    return (
      <EntryAnchor at={at}>
        <PersonalRow entry={entry} call={personal} live={props.live} />
      </EntryAnchor>
    );
  if (gmail !== null)
    return (
      <EntryAnchor at={at}>
        <GmailActivityRow entry={entry} call={gmail.call} result={gmail.result} live={props.live} />
      </EntryAnchor>
    );
  if (imessage !== null)
    return (
      <EntryAnchor at={at}>
        <IMessageActivityRow entry={entry} call={imessage.call} result={imessage.result} live={props.live} />
      </EntryAnchor>
    );
  if (github !== null)
    return (
      <EntryAnchor at={at}>
        <GithubActivityRow entry={entry} call={github.call} result={github.result} live={props.live} />
      </EntryAnchor>
    );
  if (browser !== null)
    return (
      <EntryAnchor at={at}>
        <BrowserRow
          entry={entry}
          browser={browser}
          live={props.live}
          refusal={refusal}
          notAllowed={props.notAllowed}
          asking={props.asking}
          allowed={props.allowed}
          denied={props.denied}
          temp={props.tempRoot}
          last={props.lastBrowser}
        />
      </EntryAnchor>
    );
  if (work !== null)
    return (
      <EntryAnchor at={at}>
        <WorkRow
          entry={entry}
          call={work}
          live={props.live}
          allowed={props.allowed}
          denied={props.denied}
          temp={props.tempRoot}
          folder={folder}
          asking={props.asking}
        />
      </EntryAnchor>
    );
  return (
    <EntryAnchor at={at}>
      {web !== null ? (
        <WebRow
          entry={entry}
          call={web.call}
          result={web.result}
          live={props.live}
          refusal={refusal}
          notAllowed={props.notAllowed}
          asking={props.asking}
        />
      ) : (
        <GenericRow
          entry={entry}
          live={props.live}
          refusal={refusal}
          allowed={props.allowed}
          denied={props.denied}
          temp={props.tempRoot}
        />
      )}
    </EntryAnchor>
  );
}, sameToolRow);

/**
 * Two or more tool calls in a row; the group's roving focus effect runs only when one of them changes. `active`: the
 * group is the tail of the running turn. A finished group starts closed; one with a failure or an open request opens.
 */
const ToolRunGroup = memo(
  function ToolRunGroup({
    rows,
    live,
    active,
  }: {
    rows: readonly ToolRowProps[];
    live: boolean;
    active: boolean;
  }): ReactElement {
    const failed = rows.filter((row) => row.entry.status === 'failed' && row.refusal !== 'app').length;
    const busy = live ? rows.filter((row) => row.entry.status === 'in_progress').length : 0;
    const asking = rows.some((row) => row.asking);
    const target = useContext(JumpContext).target;
    const openTick = target !== null && rows.some((row) => row.at === target.at) ? target.tick : 0;
    const marks = useMemo(() => {
      const seen = new Map<string, ReactNode>();
      for (const row of rows) {
        const mark = toolMark(row.entry, {
          mode: row.mode,
          folder: row.folder,
          refusal: row.refusal,
          names: row.names,
          login: row.login,
        });
        if (!seen.has(mark.key)) seen.set(mark.key, mark.icon);
      }
      return [...seen].map(([key, icon]) => ({ key, icon }));
    }, [rows]);
    return (
      <ToolCallGroup
        count={rows.length}
        failed={failed}
        running={busy}
        live={live}
        marks={marks}
        active={active}
        asking={asking}
        totalMs={busy > 0 ? null : groupTime(rows.map((row) => row.entry))}
        defaultOpen={failed > 0 || asking || active}
        openTick={openTick}
      >
        {rows.map((row) => (
          <ToolRow key={row.at} {...row} />
        ))}
      </ToolCallGroup>
    );
  },
  (a, b) =>
    a.live === b.live &&
    a.active === b.active &&
    a.rows.length === b.rows.length &&
    a.rows.every((row, n) => sameToolRow(row, b.rows[n]!)),
);

/** The pictures the model read in a row or a group of rows, always in view under it. */
const PicturesRow = memo(
  function PicturesRow({ rows }: { rows: readonly ToolRowProps[] }): ReactElement {
    const reads = useMemo(
      () =>
        rows.flatMap((row) => {
          const read = pictureReadOf(row.entry, row.folder);
          return read === null ? [] : [read];
        }),
      [rows],
    );
    return (
      <div className="min-w-0 pt-0.5 pr-2.5 pb-2 pl-8">
        <ThreadPictures reads={reads} />
      </div>
    );
  },
  (a, b) =>
    a.rows.length === b.rows.length &&
    a.rows.every((row, n) => row.entry === b.rows[n]!.entry && row.folder === b.rows[n]!.folder),
);

const QuestionEntryRow = memo(function QuestionEntryRow(props: {
  entry: Entry<'tool'>;
  ask: Ask;
  at: number;
  live: boolean;
  waiting: boolean;
}): ReactElement {
  return (
    <EntryAnchor at={props.at}>
      <QuestionRow entry={props.entry} ask={props.ask} live={props.live} waiting={props.waiting} />
    </EntryAnchor>
  );
});

/** A run's block drawn at entry `at`; `entryAt`: its `workflow` entry, when that is elsewhere. */
const RunBlockRow = memo(
  function RunBlockRow(props: {
    at: number;
    entryAt: number | null;
    runId: string;
    marks: TurnMarks | undefined;
    launchMark: string | null;
    temp: string | null;
  }): ReactElement {
    const block = (
      <ThreadRunBlock runId={props.runId} marks={props.marks} launchMark={props.launchMark} temp={props.temp} />
    );
    return (
      <EntryAnchor at={props.at}>
        {props.entryAt !== null && props.entryAt !== props.at ? (
          <EntryAnchor at={props.entryAt}>{block}</EntryAnchor>
        ) : (
          block
        )}
      </EntryAnchor>
    );
  },
  (a, b) =>
    a.at === b.at &&
    a.entryAt === b.entryAt &&
    a.runId === b.runId &&
    a.launchMark === b.launchMark &&
    a.temp === b.temp &&
    a.marks?.key === b.marks?.key,
);

const UserRow = memo(function UserRow(props: {
  entry: Entry<'user'>;
  at: number;
  /** It arrived live: it rises in. */
  enter: boolean;
  /** It was sent into the running answer, which this page saw end by a Stop. */
  stopped: boolean;
  rewind: MessageRewind | undefined;
  /** The names of the PDFs messages sent to the PDF tool ({@link ThreadPdf}). */
  pdfNames: ReadonlyMap<string, string>;
}): ReactElement {
  const { entry, at, rewind } = props;
  const about = useContext(AboutContext).get(at);
  if (entry.note === true) {
    const rule = neverNoteWords(entry.text);
    return rule === null ? <NoteRow text={entry.text} ts={entry.ts} /> : <ThreadRuleRow words={rule} ts={entry.ts} />;
  }
  if (entry.continued === true) {
    return (
      <RuleLabel>
        <RotateCw size={12} strokeWidth={1.75} aria-hidden="true" />
        {CHAT.continued}
      </RuleLabel>
    );
  }
  const started = hostStartWords(entry.text, props.pdfNames);
  if (started !== null) {
    return (
      <EntryAnchor at={at}>
        <EventRow icon={<FileText size={14} strokeWidth={1.75} />} label={started} text="" ts={entry.ts} />
      </EntryAnchor>
    );
  }
  const message = (
    <Message
      role="user"
      variant="chat"
      ts={entry.ts}
      enter={props.enter}
      caption={entry.interjection === true ? steerCaption(entry.ts, props.stopped) : undefined}
      footer={
        rewind !== undefined && entry.interjection !== true ? (
          <MessageActions
            text={entry.text}
            copyLabel={CHAT.copyMessage}
            menuLabel={CHAT.history.messageMenu}
            rewind={{
              label: CHAT.history.rewind,
              note: CHAT.history.rewindNote,
              off: rewind.off ?? rewind.offAt?.(at) ?? null,
              onSelect: (from) => rewind.onRewind(at, from),
            }}
            fork={
              rewind.onFork === undefined
                ? undefined
                : {
                    label: CHAT.history.forkHere,
                    note: CHAT.history.forkHereNote,
                    off: rewind.off,
                    onSelect: () => rewind.onFork?.(at),
                  }
            }
          />
        ) : (
          <CopyButton value={entry.text} label={CHAT.copyMessage} iconOnly variant="plain" />
        )
      }
    >
      {entry.attachments !== undefined && entry.attachments.length > 0 ? (
        <div className="grid gap-2">
          {entry.text !== '' ? (
            <ExpandableText lines={12} style={SENT_TEXT_STYLE}>
              <GithubText text={entry.text} />
            </ExpandableText>
          ) : null}
          <AttachmentStrip readOnly items={sentChips(entry.attachments, entry.picturesRef, entry.ts)} />
        </div>
      ) : (
        <MessageText text={entry.text} />
      )}
    </Message>
  );
  return about === undefined ? message : <AboutLine text={about}>{message}</AboutLine>;
});

const AnswerRow = memo(function AnswerRow(props: {
  text: string;
  ts: number;
  streaming: boolean;
  links: LinkRule;
  citations: ReadonlyMap<number, { title: string; host: string }> | undefined;
  onCite: ((n: number) => void) | undefined;
  ui?: UiEntryState;
  /** The entry's index in the conversation. */
  uiEntry?: number;
  uiAct?: UiAct;
}): ReactElement {
  return (
    <Message role="assistant" variant="chat" ts={props.ts} streaming={props.streaming} status={CHAT.writing}>
      <ChatMarkdown
        text={props.text}
        streaming={props.streaming}
        links={props.links}
        citations={props.citations}
        onCite={props.onCite}
        ui={props.ui}
        uiEntry={props.uiEntry}
        uiAct={props.uiAct}
      />
    </Message>
  );
});

const ThoughtRow = memo(ReasoningBlock);

const WakeEntryRow = memo(function WakeEntryRow({ entry, at }: { entry: Entry<'wake'>; at: number }): ReactElement {
  return entry.cause === 'workflow' && entry.workflow !== undefined ? (
    <EntryAnchor at={at}>
      <ThreadRunEndRow entry={entry} />
    </EntryAnchor>
  ) : (
    <WakeRow entry={entry} />
  );
});

const PlanEntryRow = memo(function PlanEntryRow({ entry, at }: { entry: Entry<'plan'>; at: number }): ReactElement {
  return (
    <EntryAnchor at={at}>
      <PlanList items={entry.entries} ts={entry.ts} />
    </EntryAnchor>
  );
});

const GoalEntryRow = memo(function GoalEntryRow({ entry, at }: { entry: Entry<'goal'>; at: number }): ReactElement {
  return (
    <EntryAnchor at={at}>
      <GoalRow entry={entry} />
    </EntryAnchor>
  );
});

const SubagentEntryRow = memo(
  function SubagentEntryRow(props: {
    entry: Entry<'subagent'>;
    at: number;
    allowed: readonly AllowedMark[] | undefined;
    denied: readonly DeniedMark[] | undefined;
    temp: string | null;
  }): ReactElement {
    return (
      <EntryAnchor at={props.at}>
        <ThreadSubagentRow entry={props.entry} marks={props.allowed} denied={props.denied} temp={props.temp} />
      </EntryAnchor>
    );
  },
  (a, b) =>
    a.entry === b.entry &&
    a.at === b.at &&
    a.temp === b.temp &&
    sameMarkList(a.allowed, b.allowed) &&
    sameMarkList(a.denied, b.denied),
);

const SubagentListRow = memo(
  ThreadSubagentList,
  (a, b) =>
    a.temp === b.temp &&
    a.items.length === b.items.length &&
    a.items.every((item, n) => {
      const other = b.items[n]!;
      return (
        item.entry === other.entry &&
        item.at === other.at &&
        sameMarkList(a.marks?.subagent.get(item.at), b.marks?.subagent.get(item.at)) &&
        sameMarkList(a.marks?.deniedSubagent.get(item.at), b.marks?.deniedSubagent.get(item.at))
      );
    }),
);

const ModelSwitchRow = memo(function ModelSwitchRow({ modelId }: { modelId: string }): ReactElement {
  return (
    <RuleLabel>
      <Cpu size={12} strokeWidth={1.75} aria-hidden="true" />
      {`Model switched to ${parseModelDisplay(modelId).name}`}
    </RuleLabel>
  );
});

const PlanModeRow = memo(PlanModeLine);
const CompactionEntryRow = memo(CompactionMark);
const RecapEntryRow = memo(RecapRow);
const NoticeEntryRow = memo(
  NoticeRow,
  (a, b) => a.entry === b.entry && a.running === b.running && (a.times ?? []).join() === (b.times ?? []).join(),
);
const OtherEntryRow = memo(EventRow);

const TurnView = memo(function TurnView(props: TurnViewProps): ReactElement | null {
  const { turn, mode, running } = props;
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [focusUrl, setFocusUrl] = useState<string | null>(null);
  const rendered: Array<[number, string]> = [];
  useEffect(() => {
    for (const [index, text] of rendered) props.shownText.set(index, text);
  });

  const finished = !running;
  const sources = useMemo(() => (finished ? turnSources(turn.entries) : []), [finished, turn.entries]);
  const lastAnswer = useMemo(() => {
    for (let i = turn.entries.length - 1; i >= 0; i -= 1) if (turn.entries[i]!.kind === 'assistant') return i;
    return -1;
  }, [turn.entries]);
  const answerSplit = useMemo(() => {
    if (sources.length === 0 || lastAnswer === -1) return null;
    const entry = turn.entries[lastAnswer] as Entry<'assistant'>;
    const split = splitAnswerSources(entry.text);
    const cited = matchCitations(split.listed, sources);
    return cited.size > 0 ? { body: split.body, cited } : null;
  }, [sources, lastAnswer, turn.entries]);
  const citations = useMemo(() => {
    if (answerSplit === null) return undefined;
    const map = new Map<number, { title: string; host: string }>();
    for (const [n, source] of answerSplit.cited) map.set(n, { title: source.title, host: source.host });
    return map;
  }, [answerSplit]);
  const sourceItems = useMemo<SourceItem[]>(() => {
    const byUrl = new Map<string, number>();
    if (answerSplit !== null)
      for (const [n, source] of answerSplit.cited) if (!byUrl.has(source.url)) byUrl.set(source.url, n);
    return sources.map((source) => {
      const n = byUrl.get(source.url);
      return { url: source.url, host: source.host, title: source.title, date: source.date, cited: n !== undefined, n };
    });
  }, [sources, answerSplit]);
  const onCite = useMemo(
    () =>
      answerSplit === null
        ? undefined
        : (n: number): void => {
            const source = answerSplit.cited.get(n);
            setSourcesOpen(true);
            setFocusUrl(source === undefined ? null : source.url);
          },
    [answerSplit],
  );

  const refused = useMemo(() => refusedCall(turn.entries, props.endOutcome), [props.endOutcome, turn.entries]);
  const notAllowed = useMemo(() => notAllowedCalls(turn.entries), [turn.entries]);
  const browserDenied = useMemo(() => browserNotAllowedCalls(turn.entries), [turn.entries]);
  const lastBrowser = useMemo(() => lastBrowserCall(turn.entries), [turn.entries]);
  const places = useContext(RunsAtContext);
  const pdfThread = useContext(PdfContext);
  const folds = useMemo(() => pictureFolds(turn.entries, turn.start), [turn.entries, turn.start]);
  const loginEnds = useContext(LoginEndsContext);
  const logins = useMemo(() => loginThread(turn.entries, loginEnds), [turn.entries, loginEnds]);
  const idle = useMemo(() => (mode === 'personal' ? idleRefusals(turn.entries) : null), [mode, turn.entries]);
  // Each drawn entry with its index in the conversation's entries.
  const all: Array<{ entry: TranscriptEntry; at: number }> = [];
  turn.entries.forEach((entry, k) => {
    if (entry.kind === 'tool' && (logins.merged.has(entry) || idle?.has(entry) === true)) return;
    if (isDrawn(entry, turn.start + k, mode, places)) all.push({ entry, at: turn.start + k });
  });
  let cut = all.length;
  if (finished) while (cut > 1 && all[cut - 1]!.entry.kind === 'model') cut -= 1;
  const drawn = all.slice(0, cut);
  const after = all.slice(cut) as Array<{ entry: Entry<'model'>; at: number }>;
  const tail = turn.entries[turn.entries.length - 1];
  const items: ReactElement[] = [];
  // Per item: a step row (folded with its neighbours into one flush run) or a block of its own.
  const work: boolean[] = [];
  const push = (node: ReactElement, step: boolean): void => {
    items.push(node);
    work.push(step);
  };
  const before = props.turnMarks?.before;
  const linesDrawn = new Set<number>();
  const pushLines = (index: number): void => {
    const marks = before?.get(index);
    if (marks === undefined || linesDrawn.has(index)) return;
    linesDrawn.add(index);
    marks.forEach((mark, n) =>
      push(<MarkRow key={`mark-${index}-${n}`} mark={mark} temp={props.tempRoot} />, isRowMark(mark)),
    );
  };
  /** A run's block drawn at entry `at`: its `workflow` entry's lines attach to the block's foot. */
  const pushBlock = (at: number, runId: string, launch: Entry<'tool'> | null): void => {
    const facts = places.runs.get(runId);
    const mark = launch === null ? undefined : props.turnMarks?.allowed.get(launch.id);
    const entryAt = facts?.entryAt ?? null;
    push(
      <RunBlockRow
        key={at}
        at={at}
        entryAt={entryAt}
        runId={runId}
        marks={props.turnMarks}
        launchMark={mark === undefined ? null : allowedWord(mark, props.tempRoot)}
        temp={props.tempRoot}
      />,
      false,
    );
    if (entryAt !== null && entryAt !== at && entryAt >= turn.start && entryAt < turn.start + turn.entries.length)
      pushLines(entryAt);
  };
  /** The block a launch call stands for: a refused launch keeps its refused row. */
  const launchBlock = (tool: TranscriptEntry, at: number): string | undefined =>
    tool.kind === 'tool' && tool !== refused?.entry ? places.blocks.get(at) : undefined;
  const toolRow = (tool: Entry<'tool'>, at: number): ToolRowProps => ({
    entry: tool,
    at,
    mode,
    live: running,
    folder: props.folder,
    tempRoot: props.tempRoot,
    refusal: tool === refused?.entry ? refused.refusal : mode === 'personal' && appRefused(tool) ? 'app' : null,
    notAllowed: notAllowed.has(tool) || browserDenied.has(tool),
    lastBrowser: tool === lastBrowser,
    allowed: props.turnMarks?.allowed.get(tool.id),
    denied: props.turnMarks?.denied.get(tool.id),
    asking: props.askCalls?.has(tool.id) === true,
    names: places.names,
    login: logins.lines.get(tool) ?? null,
  });
  let i = 0;
  while (i < drawn.length) {
    const { entry, at } = drawn[i]!;
    pushLines(at);
    const launchRun = mode === 'work' ? launchBlock(entry, at) : undefined;
    if (launchRun !== undefined && entry.kind === 'tool') {
      i += 1;
      pushBlock(at, launchRun, entry);
      continue;
    }
    const draft = !props.readOnlyDrafts && entry.kind === 'tool' ? draftOf(entry) : null;
    if (entry.kind === 'tool' && draft !== null) {
      i += 1;
      push(
        <EntryAnchor key={at} at={at}>
          <GmailDraftCard entry={entry} draft={draft} />
        </EntryAnchor>,
        false,
      );
      continue;
    }
    const imessageDraft = !props.readOnlyDrafts && entry.kind === 'tool' ? imessageDraftOf(entry) : null;
    if (entry.kind === 'tool' && imessageDraft !== null) {
      i += 1;
      push(
        <EntryAnchor key={at} at={at}>
          <IMessageDraftCard entry={entry} draft={imessageDraft} />
        </EntryAnchor>,
        false,
      );
      continue;
    }
    const proposal = mode === 'personal' ? proposalOf(entry) : null;
    if (entry.kind === 'tool' && proposal !== null) {
      i += 1;
      push(
        <EntryAnchor key={at} at={at}>
          <ThreadProposal entry={entry} proposal={proposal} />
        </EntryAnchor>,
        false,
      );
      continue;
    }
    if (entry.kind === 'tool' && entry.ask !== undefined) {
      i += 1;
      push(
        <QuestionEntryRow
          key={at}
          entry={entry}
          ask={entry.ask}
          at={at}
          live={running}
          waiting={props.askCalls?.has(entry.id) === true}
        />,
        false,
      );
      continue;
    }
    if (entry.kind === 'tool') {
      const rows: ToolRowProps[] = [];
      while (i < drawn.length) {
        const next = drawn[i]!;
        // A call that saved or set something stands alone, so its words and its Undo are always in view.
        if (mode === 'personal' && madeRecord(next.entry) && rows.length > 0) break;
        if (
          next.entry.kind !== 'tool' ||
          next.entry.ask !== undefined ||
          (!props.readOnlyDrafts && (draftOf(next.entry) !== null || imessageDraftOf(next.entry) !== null)) ||
          (mode === 'personal' && proposalOf(next.entry) !== null) ||
          (rows.length > 0 && before?.has(next.at) === true) ||
          (mode === 'work' && launchBlock(next.entry, next.at) !== undefined)
        )
          break;
        rows.push(toolRow(next.entry, next.at));
        i += 1;
        if (mode === 'personal' && madeRecord(next.entry)) break;
      }
      if (rows.length === 1) push(<ToolRow key={at} {...rows[0]!} />, true);
      else
        push(
          <ToolRunGroup key={`tools-${at}`} rows={rows} live={running} active={running && i >= drawn.length} />,
          true,
        );
      if (rows.some((row) => row.entry.pictures !== undefined && row.entry.pictures.length > 0))
        push(<PicturesRow key={`pictures-${at}`} rows={rows} />, true);
      continue;
    }
    i += 1;
    switch (entry.kind) {
      case 'user':
        push(
          <UserRow
            key={at}
            entry={entry}
            at={at}
            enter={at >= props.liveFrom}
            stopped={entry.interjection === true && props.stopped}
            rewind={props.rewind}
            pdfNames={pdfThread.names}
          />,
          entry.note === true || (entry.continued !== true && hostStartWords(entry.text, pdfThread.names) !== null),
        );
        break;
      case 'assistant': {
        const streaming = running && props.tailLive && entry === tail;
        if (streaming) rendered.push([at, entry.text]);
        const index = at - turn.start;
        push(
          <AnswerRow
            key={at}
            text={answerSplit !== null && index === lastAnswer ? answerSplit.body : entry.text}
            ts={entry.ts}
            streaming={streaming}
            links={props.links}
            citations={index === lastAnswer ? citations : undefined}
            onCite={index === lastAnswer ? onCite : undefined}
            ui={props.ui?.get(at)}
            uiEntry={at}
            uiAct={props.uiAct}
          />,
          false,
        );
        break;
      }
      case 'thinking': {
        const live = running && props.tailLive && entry === tail;
        if (live) rendered.push([at, entry.text]);
        push(
          <ThoughtRow
            key={at}
            text={entry.text}
            label={live ? CHAT.thinking : CHAT.thought}
            durationMs={live ? null : thoughtDuration(entry)}
            live={live}
            startTs={live ? entry.ts : undefined}
            asOfMs={live ? props.asOfMs : undefined}
            freshFrom={live ? freshOffset(props.shownText.get(at), entry.text) : undefined}
            links={props.links}
          />,
          true,
        );
        break;
      }
      case 'wake':
        // A run's end row pairs with its block and may hold the report's fold: it stays a block.
        push(
          <WakeEntryRow key={at} entry={entry} at={at} />,
          !(entry.cause === 'workflow' && entry.workflow !== undefined),
        );
        break;
      case 'plan':
        push(<PlanEntryRow key={at} entry={entry} at={at} />, false);
        break;
      case 'subagent': {
        if (entry.run !== undefined) {
          pushBlock(at, entry.run, null);
          break;
        }
        const group: Array<{ entry: Entry<'subagent'>; at: number }> = [{ entry, at }];
        while (i < drawn.length) {
          const next = drawn[i]!;
          if (next.entry.kind !== 'subagent' || next.entry.run !== undefined || before?.has(next.at) === true) break;
          group.push({ entry: next.entry, at: next.at });
          i += 1;
        }
        if (group.length >= SUBAGENT_LIST_FROM) {
          push(<SubagentListRow key={at} items={group} marks={props.turnMarks} temp={props.tempRoot} />, false);
          break;
        }
        for (const item of group)
          push(
            <SubagentEntryRow
              key={item.at}
              entry={item.entry}
              at={item.at}
              allowed={props.turnMarks?.subagent.get(item.at)}
              denied={props.turnMarks?.deniedSubagent.get(item.at)}
              temp={props.tempRoot}
            />,
            false,
          );
        break;
      }
      case 'model':
        if (props.switches?.includes(at) === true) push(<ModelSwitchRow key={at} modelId={entry.modelId} />, false);
        break;
      case 'plan-mode':
        push(<PlanModeRow key={at} mode={entry.mode} />, false);
        break;
      case 'compaction':
        push(<CompactionEntryRow key={at} entry={entry} />, false);
        break;
      case 'recap':
        push(<RecapEntryRow key={at} entry={entry} />, true);
        break;
      case 'goal':
        push(<GoalEntryRow key={at} entry={entry} at={at} />, true);
        break;
      case 'workflow':
        pushBlock(at, entry.runId, null);
        break;
      case 'notice':
        // While its turn runs, an episode with no end is the retry line at the thread end, not a row. A left-out
        // picture notice that reads as an earlier one of this turn is drawn in that row.
        if (!(running && entry.code === 'retry' && entry.endTs === undefined) && !folds.into.has(at))
          push(<NoticeEntryRow key={at} entry={entry} running={running} times={folds.times.get(at)} />, true);
        break;
      case 'turn-end':
        break;
      default: {
        const kind = (entry as { kind: string }).kind;
        push(<OtherEntryRow key={at} label={kind} text="" ts={(entry as { ts?: number }).ts} />, true);
      }
    }
  }

  if (before !== undefined)
    for (let k = 0; k < turn.entries.length; k += 1) if (!linesDrawn.has(turn.start + k)) pushLines(turn.start + k);

  if (sourceItems.length > 0) {
    push(
      <SourceList
        key="sources"
        sources={sourceItems}
        label={answerSplit !== null ? CHAT.sources : CHAT.sourcesFound}
        open={sourcesOpen}
        onOpenChange={(open) => {
          setSourcesOpen(open);
          if (!open) setFocusUrl(null);
        }}
        focusUrl={focusUrl}
      />,
      false,
    );
  }

  if (finished && mode === 'work')
    for (const pdf of pdfUnread(turn.entries, 0, pdfThread.running, pdfThread.started, pdfThread.session))
      push(<PdfUnreadRow key={`pdf-${pdf.id}`} pdf={pdf} onRead={pdfThread.onRead} />, false);

  const answer = finished ? answerMarkdown(turn.entries, { views: mode !== 'personal' }) : '';
  if (finished && (turn.end !== null || props.outcome !== null || turnPrompt(turn) !== null || answer !== '')) {
    const outcome = props.outcome;
    const prompt = turnPrompt(turn);
    let action: { label: string; onSelect: () => void; disabled?: boolean; disabledReason?: string } | undefined;
    const onTurnAction = props.onTurnAction;
    if (props.isLast && outcome !== null && outcome.action !== null && onTurnAction !== undefined) {
      const disabled =
        props.actionDisabledReason !== undefined &&
        outcome.action !== 'update-agent' &&
        outcome.action !== 'pick-model';
      const base = { disabled, disabledReason: props.actionDisabledReason };
      if (outcome.action === 'send-again' && prompt !== null) {
        const filesLost = turnHasFiles(turn) && props.keptFor !== prompt;
        action = {
          ...base,
          label: filesLost ? CHAT.sendAgainNoFiles : CHAT.sendAgain,
          onSelect: () => onTurnAction({ kind: 'send-again', text: prompt }),
        };
      } else if (outcome.action === 'continue')
        action = {
          ...base,
          label: CHAT.continueAnswer,
          onSelect: () => onTurnAction({ kind: 'continue', text: CHAT.continuePrompt }),
        };
      else if (outcome.action === 'update-agent' && props.canInstallAgent)
        action = { label: CHAT.updateAgent, onSelect: () => onTurnAction({ kind: 'update-agent' }) };
      else if (outcome.action === 'pick-model')
        action = { label: CHAT.pickModel, onSelect: () => onTurnAction({ kind: 'pick-model' }) };
    }
    push(
      <TurnFooter
        key="footer"
        stats={turnStats(turn.metric, turn.end)}
        statsTitle={turnStatsTitle(turn.metric, props.model)}
        outcome={
          outcome === null
            ? undefined
            : { tone: outcome.tone, text: outcome.text, detail: outcome.detail, glyph: outcome.glyph }
        }
        action={action}
        note={
          outcome?.note === undefined
            ? undefined
            : {
                text: outcome.note.text,
                action:
                  outcome.note.action === 'open-engine' ? (
                    <Link className="link" to="/engine">
                      {CHAT.engine.open}
                    </Link>
                  ) : outcome.note.action === 'unload' && props.unload !== undefined ? (
                    <UnloadButton control={props.unload} />
                  ) : undefined,
              }
        }
        copy={answer !== '' ? { value: answer, label: CHAT.copyAnswer } : undefined}
        quiet={!props.isLast}
      />,
      false,
    );
  }
  for (const { entry, at } of after)
    if (props.switches?.includes(at) === true) push(<ModelSwitchRow key={at} modelId={entry.modelId} />, false);

  // A group of run helpers' spawns alone (a run's later step after its turn ended) draws nothing here.
  if (items.length === 0) return null;
  // Each run of step rows sits edge to edge in one flush run, keyed by its first row so a growing run stays mounted.
  // The run bleeds by the rows' inline padding, which puts every mark on the prose's edge; the turn pads it back so
  // a row's hover is not clipped when the turn skips painting off screen.
  const shown: ReactElement[] = [];
  let k = 0;
  while (k < items.length) {
    if (!work[k]) {
      shown.push(items[k]!);
      k += 1;
      continue;
    }
    const first = items[k]!;
    const run: ReactElement[] = [];
    while (k < items.length && work[k]) {
      run.push(items[k]!);
      k += 1;
    }
    shown.push(
      <RowLookContext.Provider key={`run-${String(first.key)}`} value="flush">
        <PicturesBelowContext.Provider value={true}>
          <div className="-mx-2.5 grid min-w-0">{run}</div>
        </PicturesBelowContext.Provider>
      </RowLookContext.Provider>,
    );
  }
  return (
    <div
      data-turn={turn.start}
      className="-mx-2.5 grid min-w-0 gap-3 px-2.5"
      style={props.offscreen ? OFFSCREEN : undefined}
    >
      {shown}
    </div>
  );
}, sameTurn);

/** The prompt read of a wait line: done of total, or a busy track with no fill while nothing is counted yet. */
function ReadMeter({ progress }: { progress: ReadCounts }): ReactElement {
  const done = progress.done;
  if (done === undefined) return <Placeholder width="12rem" height={4} radius="pill" className="min-w-0" />;
  return (
    <Meter
      label={CHAT.pendingReadMeter}
      value={done}
      max={progress.total}
      formatValue={() => fill(CHAT.pendingReadCount, { done: formatCount(done), total: formatCount(progress.total) })}
      size="dense"
      warnAt={2}
      dangerAt={2}
      busy
      className="w-48 min-w-0"
    />
  );
}

function PendingRow(props: {
  creating: boolean;
  continuing: boolean;
  turn: TurnState | null;
  host: ChatThreadProps['host'];
  model: string | null;
  conversationId: string | null;
  /** No stream event for 3 s while the turn runs. */
  quiet: boolean;
  /** The turn has shown work. */
  work: boolean;
  /** Start of this wait (epoch ms): the clock counts from it; null shows no clock. */
  since: number | null;
  /** The PDF pages the turn's message carries. */
  pages: number;
  modelSize: ChatThreadProps['modelSize'];
  onStatus: ChatThreadProps['onStatus'];
}): ReactElement {
  const since = props.since;
  const phase = props.turn?.phase ?? null;
  const loading = loadFor(props.host?.loading ?? [], props.model);
  const answers = props.host?.answers ?? [];
  const row = pendingRow({
    creating: props.creating,
    phase,
    wait: props.turn?.wait ?? null,
    model: props.model,
    loading,
    inference: props.host?.inference ?? null,
    quiet: props.quiet,
    full: fullLimit(answers, props.model, props.turn?.startedAt ?? null),
    continuing: props.continuing,
    work: props.work,
    pages: props.pages,
    engine: engineWait({
      requests: props.host?.requests ?? [],
      session: props.conversationId,
      model: props.model,
      since,
      hidden: answers.find((entry) => entry.modelId === props.model)?.queued ?? 0,
    }),
  });
  const loadModel = row.kind === 'load' ? row.modelId : null;
  const variant = loadVariant(loadModel ?? '', loading, props.host?.resident ?? []);
  const loadStatus =
    loadModel === null
      ? null
      : variant === 'in-memory'
        ? CHAT.load.inMemory
        : fill(CHAT.load.status, { model: parseModelDisplay(loadModel).name });
  const onStatus = props.onStatus;
  useEffect(() => {
    if (loadStatus !== null) onStatus?.(loadStatus);
  }, [loadStatus, onStatus]);
  if (row.kind === 'label') {
    const progress = row.progress;
    return (
      <WaitLine
        orb={row.orb}
        text={row.text}
        enter
        trail={
          <>
            {progress === undefined ? null : <ReadMeter progress={progress} />}
            {since === null || props.creating ? null : <WaitClock since={since} />}
          </>
        }
      />
    );
  }
  const loadSince =
    variant === 'loading' && loading !== null ? loading.startedAt : (props.turn?.startedAt ?? Date.now());
  return (
    <Message role="assistant" variant="chat" enter>
      <LoadCard
        modelId={row.modelId}
        variant={variant}
        other={loading?.modelId ?? null}
        since={loadSince}
        sizeBytes={props.modelSize?.(row.modelId) ?? null}
        progress={variant === 'loading' ? loading : null}
      />
    </Message>
  );
}

/** The thread end while the agent compacts: one wait line with the fold orb, and a note the first time. */
function CompactionRow(props: {
  compaction: CompactionState;
  requests: ChatHostState['requests'];
  conversationId: string | null;
  /** No earlier compaction in this conversation. */
  first: boolean;
  onStatus: ChatThreadProps['onStatus'];
}): ReactElement {
  const detail = compactionDetail({
    requests: props.requests,
    session: props.conversationId,
    since: props.compaction.startedAt,
  });
  const progress = detail?.progress;
  const modelSwitch = props.compaction.reason === 'model-switch';
  const label = modelSwitch ? CHAT.compactingModelSwitch : CHAT.compacting;
  const help = modelSwitch ? CHAT.compactingModelSwitchHelp : props.first ? CHAT.compactingHelp : null;
  const onStatus = props.onStatus;
  useEffect(() => {
    onStatus?.(label);
  }, [onStatus, label]);
  return (
    <div className="grid min-w-0 gap-1" data-compaction-line="">
      <WaitLine
        orb="fold"
        text={label}
        enter
        trail={
          <>
            {detail === null ? null : <span className="min-w-0 truncate text-caption text-muted">{detail.text}</span>}
            {progress === undefined ? null : <ReadMeter progress={progress} />}
            <WaitClock since={props.compaction.startedAt} />
          </>
        }
      />
      {help !== null ? (
        <p className="text-caption text-muted" style={{ paddingInlineStart: 'calc(20px + var(--space-2))' }}>
          {help}
        </p>
      ) : null}
    </div>
  );
}

/** The thread end while a recap is written: "Writing a recap…" and its clock; said once. */
function RecapWaitRow(props: { since: number; onStatus: ChatThreadProps['onStatus'] }): ReactElement {
  const onStatus = props.onStatus;
  useEffect(() => {
    onStatus?.(CHAT.history.recapSaid);
  }, [onStatus]);
  return (
    <div className="grid min-w-0" data-recap-line="">
      <WaitLine orb="think" text={CHAT.history.recapWriting} enter trail={<WaitClock since={props.since} />} />
    </div>
  );
}

type Ask = NonNullable<Entry<'tool'>['ask']>;

/** A question row's texts, cut: the question as the card takes it, an answer as the answer route takes own text. */
const ASK_QUESTION_CHARS = 1_000;
const ASK_ANSWER_CHARS = 4_000;
const ASK_SENTENCE_CHARS = 16_384;

/** Model text cut to `max` characters with "…", never inside a surrogate pair, then with hidden characters shown. */
function askText(text: string, max: number): string {
  if (text.length <= max) return visibleText(text);
  let end = max;
  const code = text.charCodeAt(end - 1);
  if (code >= 0xd800 && code <= 0xdbff) end -= 1;
  return `${visibleText(text.slice(0, end))}…`;
}

/** Where a question call ended, after "Asked 2 questions"; null when the row says nothing more. */
function questionState(entry: Entry<'tool'>, ask: Ask, live: boolean, waiting: boolean): string | null {
  if (waiting) return CHAT.ask.rowWaiting;
  if (entry.status === 'failed') return CHAT.ask.rowFailed;
  const result = ask.result;
  if (result === null) return live ? null : CHAT.ask.rowUnfinished;
  switch (result.kind) {
    case 'answered':
      return CHAT.ask.rowAnswered;
    case 'none':
      return CHAT.ask.rowNone;
    case 'discuss':
      return CHAT.ask.rowDiscuss;
    case 'plan-now':
      return CHAT.ask.rowPlanNow;
    case 'text':
      return null;
  }
}

/** One answer as the row shows it: the picks, then the user's own text; an answer read only as written stays so. */
function answerText(answer: Extract<Ask['result'], { kind: 'answered' }>['answers'][number]): string {
  if (answer === null) return CHAT.ask.noAnswer;
  if ('raw' in answer) return askText(answer.raw, ASK_ANSWER_CHARS);
  const picks = askText(answer.picks.join(', '), ASK_ANSWER_CHARS);
  if (answer.other === null) return picks;
  const other = askText(answer.other, ASK_ANSWER_CHARS);
  return picks === '' ? other : `${picks} · ${other}`;
}

/**
 * The agent's question call: what it asked and what came back. Drawn from the stored call alone, so it reads the same
 * live and after a restart; never folded into a run of tool rows. Every text is plain.
 */
function QuestionRow({
  entry,
  ask,
  live,
  waiting,
}: {
  entry: Entry<'tool'>;
  ask: Ask;
  live: boolean;
  /** Its card is open now. */
  waiting: boolean;
}): ReactElement {
  const n = ask.questions.length;
  const head = n === 1 ? CHAT.ask.row : fill(CHAT.ask.rowMany, { n });
  const state = questionState(entry, ask, live, waiting);
  const result = ask.result;
  return (
    <div className="min-w-0" data-question-row="" data-question-state={result?.kind ?? (waiting ? 'waiting' : 'open')}>
      <Disclosure
        title={
          <span className="flex min-w-0 items-center gap-2">
            <CircleHelp size={14} strokeWidth={1.75} aria-hidden="true" className="flex-none text-question" />
            <span className="min-w-0 truncate">
              <span className="text-question" data-question-head="">
                {head}
              </span>
              {state === null ? null : <span className="text-secondary">{` · ${state}`}</span>}
            </span>
          </span>
        }
      >
        <div className="grid min-w-0 gap-2 pb-2 ps-8 text-body">
          {result?.kind === 'answered' ? (
            <dl className="m-0 grid min-w-0 gap-2">
              {ask.questions.map((question, index) => (
                <div key={index} className="grid min-w-0 gap-0.5">
                  <dt className="whitespace-pre-wrap text-secondary [overflow-wrap:anywhere]">
                    {askText(question.text, ASK_QUESTION_CHARS)}
                  </dt>
                  <dd className="m-0 whitespace-pre-wrap [overflow-wrap:anywhere]">
                    {answerText(result.answers[index] ?? null)}
                  </dd>
                </div>
              ))}
            </dl>
          ) : (
            <ul className="m-0 grid min-w-0 list-none gap-1 p-0">
              {ask.questions.map((question, index) => (
                <li key={index} className="whitespace-pre-wrap text-secondary [overflow-wrap:anywhere]">
                  {askText(question.text, ASK_QUESTION_CHARS)}
                </li>
              ))}
            </ul>
          )}
          {result?.kind === 'text' ? (
            <p className="m-0 whitespace-pre-wrap [overflow-wrap:anywhere]" data-question-text="">
              {askText(result.text, ASK_SENTENCE_CHARS)}
            </p>
          ) : null}
        </div>
      </Disclosure>
    </div>
  );
}

/**
 * The thread end while the agent sends a model request again: what happened and the try, the engine's read of the new
 * request when it lists one, and the clock since the first try of this episode.
 */
function RetryRow(props: {
  entry: RetryNotice;
  requests: ChatHostState['requests'];
  conversationId: string | null;
}): ReactElement {
  const progress = retryReading({
    requests: props.requests,
    session: props.conversationId,
    since: props.entry.ts,
  });
  return (
    <div className="grid min-w-0" data-retry-line={props.entry.cause}>
      <WaitLine
        orb="hold"
        text={retryLine(props.entry)}
        enter
        trail={
          <>
            {progress === null ? null : <ReadMeter progress={progress} />}
            <WaitClock since={props.entry.ts} />
          </>
        }
      />
    </div>
  );
}

/** A hook batch shows at the thread end from this age: most hooks end well before it. */
const HOOK_WAIT_MS = 1_000;

/** True once `since` (epoch ms) is `ms` old; false while it is null. */
function useOlderThan(since: number | null, ms: number): boolean {
  const [, setTick] = useState(0);
  const old = since !== null && Date.now() - since >= ms;
  useEffect(() => {
    if (since === null || old) return;
    const timer = setTimeout(() => setTick((n) => n + 1), since + ms - Date.now());
    return () => clearTimeout(timer);
  }, [since, ms, old]);
  return old;
}

/** The thread end while the agent waits on a slow batch of hooks: how many and when, and the clock since it started. */
function HookRow(props: { hookRun: HookRunState; onStatus: ChatThreadProps['onStatus'] }): ReactElement {
  const { event, tool } = props.hookRun;
  const onStatus = props.onStatus;
  useEffect(() => {
    onStatus?.(fill(CHAT.hook.status, { when: hookWhen(event, tool) }));
  }, [onStatus, event, tool]);
  return (
    <div className="grid min-w-0" data-hook-line={props.hookRun.event}>
      <WaitLine
        orb="hold"
        text={hookWaitLine(props.hookRun)}
        enter
        trail={<WaitClock since={props.hookRun.startedAt} />}
      />
    </div>
  );
}

/** The marks of each turn, by the turn's first entry index. */
function marksByTurn(
  placed: ReturnType<typeof placeMarks>,
  turns: readonly ThreadTurn[],
  entries: readonly TranscriptEntry[],
  places: RunsAt,
): Map<number, TurnMarks> {
  const out = new Map<number, TurnMarks>();
  const turnOf = (index: number): ThreadTurn | undefined => {
    let lo = 0;
    let hi = turns.length - 1;
    let found: ThreadTurn | undefined;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (turns[mid]!.start <= index) {
        found = turns[mid];
        lo = mid + 1;
      } else hi = mid - 1;
    }
    return found;
  };
  const slot = (turn: ThreadTurn): TurnMarks => {
    let marks = out.get(turn.start);
    if (marks === undefined) {
      marks = {
        before: new Map(),
        allowed: new Map(),
        subagent: new Map(),
        denied: new Map(),
        deniedSubagent: new Map(),
        key: '',
      };
      out.set(turn.start, marks);
    }
    return marks;
  };
  for (const [index, list] of placed.before) {
    const turn = turnOf(index);
    if (turn === undefined) continue;
    const marks = slot(turn);
    marks.before.set(index, list);
    marks.key += `|${index}:${list.map(markKey).join(',')}`;
  }
  if (placed.allowed.size > 0) {
    entries.forEach((entry, index) => {
      if (entry.kind !== 'tool') return;
      const mark = placed.allowed.get(entry.id);
      const turn = mark === undefined ? undefined : turnOf(index);
      if (mark === undefined || turn === undefined) return;
      const marks = slot(turn);
      marks.allowed.set(entry.id, mark);
      marks.key += `|${markKey(mark)}`;
    });
  }
  // A run's agent is drawn in the run's block: its calls go to the block's turn.
  const drawnAt = (index: number): number => {
    const entry = entries[index];
    return entry?.kind === 'subagent' && entry.run !== undefined
      ? (places.runs.get(entry.run)?.place.at ?? index)
      : index;
  };
  if (placed.bySubagent.size > 0) {
    // A child with more than one entry lists its calls under the last one.
    const last = new Map<string, number>();
    entries.forEach((entry, index) => {
      if (entry.kind === 'subagent' && placed.bySubagent.has(entry.childId)) last.set(entry.childId, index);
    });
    for (const [child, index] of last) {
      const turn = turnOf(drawnAt(index));
      const list = placed.bySubagent.get(child);
      if (turn === undefined || list === undefined) continue;
      const marks = slot(turn);
      marks.subagent.set(index, list);
      marks.key += `|s${index}:${list.map(markKey).join(',')}`;
    }
  }
  if (placed.denied.size > 0) {
    entries.forEach((entry, index) => {
      if (entry.kind !== 'tool') return;
      const mark = placed.denied.get(entry.id);
      const turn = mark === undefined ? undefined : turnOf(index);
      if (mark === undefined || turn === undefined) return;
      const marks = slot(turn);
      marks.denied.set(entry.id, mark);
      marks.key += `|${markKey(mark)}`;
    });
  }
  if (placed.deniedBySubagent.size > 0) {
    const last = new Map<string, number>();
    entries.forEach((entry, index) => {
      if (entry.kind === 'subagent' && placed.deniedBySubagent.has(entry.childId)) last.set(entry.childId, index);
    });
    for (const [child, index] of last) {
      const turn = turnOf(drawnAt(index));
      const list = placed.deniedBySubagent.get(child);
      if (turn === undefined || list === undefined) continue;
      const marks = slot(turn);
      marks.deniedSubagent.set(index, list);
      marks.key += `|x${index}:${list.map(markKey).join(',')}`;
    }
  }
  return out;
}

/** The work of a turn has started: anything but its prompt, model switches and side entries (notices, notes). */
function hasWork(turn: ThreadTurn | undefined): boolean {
  return (
    turn !== undefined &&
    turn.entries.some(
      (entry) => !(entry.kind === 'user' || entry.kind === 'wake' || entry.kind === 'model' || isSideEntry(entry)),
    )
  );
}

/** Something of a running turn moves on screen: a drawn tool row runs, or text or a thought got an event in 3 s. */
function moving(turn: ThreadTurn, mode: ChatMode, quiet: boolean): boolean {
  for (const entry of turn.entries) {
    if (entry.kind !== 'tool' || (mode !== 'work' && entry.name === 'search_tool')) continue;
    const status = toolStatus(entry.status).status;
    if (status === 'running' || status === 'pending') return true;
  }
  const tail = turn.entries[turn.entries.length - 1];
  return !quiet && (tail?.kind === 'assistant' || tail?.kind === 'thinking');
}

/** The last group that holds a turn (a prompt, a wake or a stored end); the last group when none does. */
function lastTurnIndex(list: readonly ThreadTurn[]): number {
  for (let i = list.length - 1; i >= 0; i -= 1) {
    const turn = list[i]!;
    if (turn.end !== null || turnStartedAt(turn) !== null) return i;
  }
  return list.length - 1;
}

/** The newest time of a turn's steps (a step's end, else its start); null when none carries one. */
function lastStepAt(turn: ThreadTurn): number | null {
  let at = 0;
  for (const entry of turn.entries) {
    if (isSideEntry(entry)) continue;
    const end = 'endTs' in entry && entry.endTs !== undefined ? entry.endTs : entry.ts;
    if (end > at) at = end;
  }
  return at > 0 ? at : null;
}

/** Status sentence of a finished turn; `model`: the agent could not use the conversation's model. */
function endSentence(outcome: OutcomeLine | null, model: ModelSwitch | undefined): string {
  if (outcome === null) return CHAT.status.finished;
  if (model === undefined) return outcome.text;
  const head = modelHeadline(model);
  return `${outcome.text} ${head.endsWith('.') ? head : `${head}.`}`;
}

/** `next`, with each turn equal to one of `previous` (same start, end, metric and entry objects) replaced by it. */
function keptTurns(next: ThreadTurn[], previous: readonly ThreadTurn[]): ThreadTurn[] {
  if (previous.length === 0) return next;
  let p = 0;
  for (let n = 0; n < next.length; n += 1) {
    const turn = next[n]!;
    while (p < previous.length && previous[p]!.start < turn.start) p += 1;
    const old = previous[p];
    if (
      old !== undefined &&
      old.start === turn.start &&
      old.end === turn.end &&
      old.metric === turn.metric &&
      sameEntries(old.entries, turn.entries)
    )
      next[n] = old;
  }
  return next;
}

/**
 * The turns of `entries` from the turns of its shape ({@link entryShape}): only a turn that holds a `changed` index
 * is copied, with that entry in it. A turn's entries are `entries[start, start + length)`, so an index maps by offset.
 */
function withChanged(
  list: readonly ThreadTurn[],
  entries: readonly TranscriptEntry[],
  changed: readonly number[],
): readonly ThreadTurn[] {
  if (changed.length === 0) return list;
  const out = [...list];
  const copied = new Set<number>();
  for (const index of changed) {
    const t = turnIndexOf(out, index);
    const turn = out[t];
    const entry = entries[index];
    if (turn === undefined || entry === undefined) continue;
    const k = index - turn.start;
    if (k >= turn.entries.length || turn.entries[k] === entry) continue;
    const fresh = copied.has(t) ? turn : { ...turn, entries: [...turn.entries] };
    fresh.entries[k] = entry;
    out[t] = fresh;
    copied.add(t);
  }
  return out;
}

/**
 * A live conversation as a flat thread: each turn's prompt, thinking, tool rows, answer, sources and footer, in the
 * order they arrived. Only the running turn re-renders while text streams.
 */
export const ChatThread = memo(function ChatThread(props: ChatThreadProps): ReactElement {
  const { mode, entries, turns } = props;
  const running = props.turn !== null;
  // While text streams, `shape` keeps its object: what reads no answer or thought text is keyed on it, and only the
  // turns that hold new text are copied.
  const { shape, changed } = entryShape(entries);
  const turnsKept = useRef<readonly ThreadTurn[]>([]);
  const shapeTurns = useMemo(() => keptTurns(splitTurns(shape, turns), turnsKept.current), [shape, turns]);
  const list = useMemo(() => {
    const next = withChanged(shapeTurns, entries, changed);
    turnsKept.current = next;
    return next;
  }, [shapeTurns, entries, changed]);
  // The rule keeps its identity while the hosts stay the same, so finished turns do not re-render on each event.
  const hostsKey = useMemo(
    () => (mode !== 'work' ? [...conversationHosts(shape)].sort().join('\n') : null),
    [shape, mode],
  );
  const links = useMemo<LinkRule>(
    () =>
      hostsKey === null
        ? { mode: 'work' }
        : { mode: 'chat', hosts: new Set(hostsKey === '' ? [] : hostsKey.split('\n')) },
    [hostsKey],
  );
  const [liveFrom] = useState(() => entries.length - (props.creating === true ? 1 : 0));
  const shownText = useRef(new Map<number, string>()).current;
  const [mounted, setMounted] = useState(MOUNTED_TURNS);
  const root = useScrollRoot();
  const before = useRef<number | null>(null);

  useLayoutEffect(() => {
    const height = before.current;
    before.current = null;
    if (height === null || root === null) return;
    root.scrollTop += root.scrollHeight - height;
  }, [mounted, root]);

  const placesKept = useRef<RunsAt | undefined>(undefined);
  const places = useMemo(() => {
    const next = runsAt(shape, placesKept.current);
    placesKept.current = next;
    return next;
  }, [shape]);
  const marks = props.marks;
  const placed = useMemo(
    () => (marks === undefined || marks.length === 0 ? null : placeMarks(shape, marks)),
    [shape, marks],
  );
  const turnMarks = useMemo(
    () => (placed === null ? null : marksByTurn(placed, shapeTurns, shape, places)),
    [placed, shapeTurns, shape, places],
  );

  // A jump mounts the turn it lands in first, then scrolls to it once that turn is drawn.
  const staticMotion = useStaticMotion();
  const listNow = useRef(list);
  useLayoutEffect(() => {
    listNow.current = list;
  });
  const [jumpTarget, setJumpTarget] = useState<{ at: number; tick: number } | null>(null);
  const jumpTo = useMemo(
    () =>
      (at: number): void => {
        setMounted((n) => mountedFor(listNow.current, at, n));
        setJumpTarget((previous) => ({ at, tick: (previous?.tick ?? 0) + 1 }));
      },
    [],
  );
  useLayoutEffect(() => {
    if (jumpTarget === null) return;
    const box = entryBox(document.querySelector(`[data-entry-at="${String(jumpTarget.at)}"]`));
    if (box === null) return;
    leaveEnd(root);
    box.scrollIntoView({ block: 'center', behavior: staticMotion ? 'auto' : 'smooth' });
    box.setAttribute('data-entry-flash', '');
    const timer = setTimeout(() => box.removeAttribute('data-entry-flash'), ENTRY_FLASH_MS);
    return () => clearTimeout(timer);
  }, [root, jumpTarget, staticMotion]);
  const jumpRef = props.jumpRef;
  useLayoutEffect(() => {
    if (jumpRef === undefined) return;
    jumpRef.current = jumpTo;
    return () => {
      if (jumpRef.current === jumpTo) jumpRef.current = null;
    };
  }, [jumpRef, jumpTo]);
  const threadJump = useMemo<ThreadJump>(() => ({ to: jumpTo, target: jumpTarget }), [jumpTo, jumpTarget]);

  const last = list[list.length - 1];
  const lastIndex = list.length - 1;
  const hidden = props.isWhole === true ? 0 : Math.max(0, list.length - mounted);
  const visible = list.slice(hidden);
  const inserts = props.inserts;
  const insertsAt = useMemo(() => {
    const at = new Map<number, ReactElement[]>();
    for (const [index, node] of inserts ?? []) {
      const start = shapeTurns[turnIndexOf(shapeTurns, index)]?.start;
      if (start === undefined) continue;
      const nodes = at.get(start) ?? [];
      nodes.push(<Fragment key={index}>{node}</Fragment>);
      at.set(start, nodes);
    }
    return at;
  }, [inserts, shapeTurns]);
  // A turn runs before its prompt entry arrives: until then the last turn is the previous, ended one.
  const liveLast = running && last !== undefined && last.end === null;
  const switches = useMemo(() => shownSwitches(shapeTurns, liveLast), [shapeTurns, liveLast]);
  // The live end is the last turn's: a group after it of only a recap or a compaction holds no turn of its own.
  const endIndex = lastTurnIndex(list);
  const endTurn = list[endIndex];
  const endLive = liveLast && endIndex === lastIndex;
  const appEnds = props.host?.appEnds;
  const conversationId = props.conversationId ?? null;
  const app = (next: ThreadTurn | undefined): AppEndContext | undefined =>
    appEnds === undefined || appEnds.length === 0 || conversationId === null
      ? undefined
      : { ends: appEnds, conversationId, next: next === undefined ? null : { startedAt: turnStartedAt(next) } };
  const reportUnfinished = props.reportUnfinished !== false;
  const endLine =
    endTurn === undefined
      ? null
      : turnOutcome(endTurn, {
          last: true,
          running: endLive,
          live: props.lastEnd,
          mode,
          app: app(undefined),
          reportUnfinished,
        });
  const note =
    endLine === null || endLive || props.lastEnd == null
      ? null
      : engineNote({
          loading: loadFor(props.host?.loading ?? [], props.model ?? null),
          unsent: props.lastEnd.unsent === true,
          model: props.model ?? null,
          resident: props.host?.resident ?? [],
          formatSize: formatBytes,
        });
  const lastOutcome = endLine === null || note === null ? endLine : { ...endLine, note };
  // The disk keeps only "cancelled": a turn this page saw end keeps the outcome it was told (a deny stays a deny).
  const endsSeen = useRef({
    owner: props.conversationId ?? null,
    ends: new Map<number, NonNullable<ConversationState['lastEnd']>>(),
    byTurnId: new Map<string, number>(),
  }).current;
  if (endsSeen.owner !== (props.conversationId ?? null)) {
    endsSeen.owner = props.conversationId ?? null;
    endsSeen.ends.clear();
    endsSeen.byTurnId.clear();
  }
  const seenEnds = endsSeen.ends;
  const seenByTurnId = endsSeen.byTurnId;
  if (endTurn !== undefined && !endLive && props.lastEnd != null && props.lastEnd.outcome !== undefined) {
    seenEnds.set(endTurn.start, props.lastEnd);
    if (props.lastEnd.turnId !== undefined) seenByTurnId.set(props.lastEnd.turnId, endTurn.start);
  } else if (
    endLive &&
    endTurn !== undefined &&
    endTurn.entries.some((entry) => entry.kind === 'wake') &&
    props.turn?.origin === 'wake' &&
    props.lastEnd != null &&
    props.lastEnd.outcome !== undefined &&
    props.lastEnd.blocked === undefined &&
    props.lastEnd.unsent !== true
  ) {
    // A wake turn starts without clearing `lastEnd`, so on a same-frame wake, intermediate wake render, or remount
    // during the wake `props.lastEnd` still belongs to the immediately preceding cancelled turn.
    let prev: ThreadTurn | undefined;
    for (let i = endIndex - 1; i >= 0; i -= 1) {
      const candidate = list[i]!;
      if (candidate.end !== null || turnStartedAt(candidate) !== null) {
        prev = candidate;
        break;
      }
    }
    const owner = props.lastEnd.turnId === undefined ? undefined : seenByTurnId.get(props.lastEnd.turnId);
    if (
      prev !== undefined &&
      prev.end !== null &&
      prev.end.stopReason === 'cancelled' &&
      (owner === undefined || owner === prev.start || (endTurn !== undefined && owner === endTurn.start))
    ) {
      if (endTurn !== undefined && owner === endTurn.start) {
        const stale = seenEnds.get(endTurn.start);
        if (stale === props.lastEnd || (stale !== undefined && stale.turnId === props.lastEnd.turnId)) {
          seenEnds.delete(endTurn.start);
        }
      }
      seenEnds.set(prev.start, props.lastEnd);
      if (props.lastEnd.turnId !== undefined) seenByTurnId.set(props.lastEnd.turnId, prev.start);
    }
  }
  const answered = liveLast && last.entries.some((entry) => entry.kind === 'assistant');

  const announce = useRef<{ started: number | null; end: ConversationState['lastEnd'] }>({
    started: answered ? last.start : null,
    end: props.lastEnd,
  });
  const onStatus = props.onStatus;
  useEffect(() => {
    const seen = announce.current;
    if (answered) {
      if (seen.started !== last.start) {
        seen.started = last.start;
        onStatus?.(CHAT.status.started);
      }
    }
    if (props.lastEnd !== seen.end) {
      seen.end = props.lastEnd;
      const end = props.lastEnd;
      if (end !== null && !running)
        onStatus?.(endSentence(lastOutcome, end.outcome === undefined ? undefined : end.model));
    }
  });
  // A picture notice or a recap is said once when it arrives while the thread shows; never one the thread opened with.
  const picturesSeen = useRef<{ owner: string | null; length: number } | null>(null);
  const owner = props.conversationId ?? null;
  useEffect(() => {
    const seen = picturesSeen.current;
    if (seen === null || seen.owner !== owner || entries.length < seen.length) {
      picturesSeen.current = { owner, length: entries.length };
      return;
    }
    for (let i = seen.length; i < entries.length; i += 1) {
      const entry = entries[i]!;
      if (entry.kind === 'notice' && entry.code === 'picture') onStatus?.(pictureHeadline(entry));
      else if (entry.kind === 'notice' && (entry.code === 'hook' || entry.code === 'hook-note'))
        onStatus?.(hookHeadline(entry));
      else if (entry.kind === 'recap') onStatus?.(fill(CHAT.history.recapStatus, { text: entry.text }));
    }
    seen.length = entries.length;
  }, [entries, owner, onStatus]);

  const timing = running && props.turn?.phase === 'running';
  const [quiet, setQuiet] = useState(false);
  useEffect(() => {
    setQuiet(false);
    if (!timing) return;
    const timer = setTimeout(() => setQuiet(true), QUIET_MS);
    return () => clearTimeout(timer);
  }, [timing, props.asOfMs]);
  const working = liveLast && hasWork(last);
  const compaction = props.compaction ?? null;
  // The thread end, first match wins: an open request, the compaction line, the retry line, the pending rule.
  const retry = liveLast && compaction === null && props.asking !== true ? openRetry(props.retry) : null;
  const hookOld = useOlderThan(props.hookRun?.startedAt ?? null, HOOK_WAIT_MS);
  const hook =
    props.hookRun != null && hookOld && compaction === null && retry === null && props.asking !== true
      ? props.hookRun
      : null;
  const pending =
    compaction === null &&
    retry === null &&
    hook === null &&
    (props.creating === true || running) &&
    !(working && (props.asking === true || moving(last, mode, quiet)));
  // A recap can only start with no answer running; one that starts drops it.
  const recapWait =
    props.recap != null && !running && props.creating !== true && compaction === null && retry === null
      ? props.recap
      : null;
  const retrySaid = useRef<{ ts: number | null; open: boolean }>({ ts: null, open: false });
  useEffect(() => {
    const said = retrySaid.current;
    if (retry !== null) {
      if (said.ts !== retry.ts) onStatus?.(fill(CHAT.retry.status, { cause: CHAT.retry.cause[retry.cause] }));
      said.ts = retry.ts;
      said.open = true;
      return;
    }
    if (!said.open) return;
    said.open = false;
    const ended = props.retry ?? null;
    if (running && ended !== null && ended.ts === said.ts && ended.outcome === 'recovered')
      onStatus?.(CHAT.retry.statusBack);
  });
  const turnStart = props.turn !== null && props.turn.startedAt > 0 ? props.turn.startedAt : null;
  const waitSince = (working ? lastStepAt(last) : null) ?? turnStart;
  const runs = props.runs;
  const agentAsks = props.agentAsks;
  const onStopRun = props.onStopRun;
  const live = props.live;
  const agentLive = props.agentLive ?? true;
  const requests = props.host?.requests ?? NO_RUNS.requests;
  const taskLiveSource = useMemo<TaskLiveSource>(() => ({ live, agentLive }), [live, agentLive]);
  const threadRuns = useMemo<ThreadRuns>(
    () => ({
      runs: runs ?? NO_RUNS.runs,
      onStop: onStopRun,
      live,
      agentLive,
      announce: onStatus,
      requests,
    }),
    [runs, onStopRun, live, agentLive, onStatus, requests],
  );
  const namesKept = useRef<ReadonlyMap<string, string>>(new Map());
  const pdfNamesKept = useMemo(() => {
    const next = pdfNames(shape);
    const kept = namesKept.current;
    if (kept.size === next.size && [...next].every(([id, name]) => kept.get(id) === name)) return kept;
    namesKept.current = next;
    return next;
  }, [shape]);
  const pdfStarted = useMemo(() => startedPdfs(places), [places]);
  const pdfRunning = liveLast || props.creating === true;
  const onReadPdf = props.onReadPdf;
  const pdfSession = props.conversationId ?? null;
  const threadPdf = useMemo<ThreadPdf>(
    () => ({ names: pdfNamesKept, started: pdfStarted, running: pdfRunning, session: pdfSession, onRead: onReadPdf }),
    [pdfNamesKept, pdfStarted, pdfRunning, pdfSession, onReadPdf],
  );
  const readOnlyDrafts = props.readOnlyDrafts === true;
  const hasDraft = useMemo(
    () => !readOnlyDrafts && shape.some((entry) => entry.kind === 'tool' && draftOf(entry) !== null),
    [readOnlyDrafts, shape],
  );
  const threadDrafts = useThreadDrafts(pdfSession, hasDraft);
  const hasIMessageDraft = useMemo(
    () => !readOnlyDrafts && shape.some((entry) => entry.kind === 'tool' && imessageDraftOf(entry) !== null),
    [readOnlyDrafts, shape],
  );
  const imessageThreadDrafts = useIMessageThreadDrafts(pdfSession, hasIMessageDraft);
  const agentHandlers = props.agentHandlers;
  const openAgent = props.openAgent ?? null;
  const marksOpen = props.agentMarksOpen ?? null;
  const threadAgents = useMemo<ThreadAgents>(
    () => ({ live, asks: agentAsks ?? NO_AGENTS.asks, handlers: agentHandlers, openId: openAgent, marksOpen }),
    [live, agentAsks, agentHandlers, openAgent, marksOpen],
  );
  const wakeReports = useMemo(() => wakeReportsOf(live, shape), [live, shape]);
  const helpersKept = useRef<ReadonlyMap<string, readonly AgentRowData[]> | undefined>(undefined);
  const helpersByRun = useMemo(() => {
    const next = runAgents(shape, helpersKept.current);
    helpersKept.current = next;
    return next;
  }, [shape]);
  const subagentsKept = useRef<ReadonlyMap<string, AgentRowData> | undefined>(undefined);
  const subagentsById = useMemo(() => {
    const next = subagentRows(shape, subagentsKept.current);
    subagentsKept.current = next;
    return next;
  }, [shape]);
  const onRemoveRule = props.onRemoveRule;
  const threadRules = useMemo<ThreadRules>(
    () => ({ ids: ruleIds(marks), onRemove: onRemoveRule }),
    [marks, onRemoveRule],
  );

  const thread = (
    <TaskLiveContext.Provider value={taskLiveSource}>
      <RunsContext.Provider value={threadRuns}>
        <AgentsContext.Provider value={threadAgents}>
          <RulesContext.Provider value={threadRules}>
            <WakeReportsContext.Provider value={wakeReports}>
              <div ref={props.contentRef} className="grid min-w-0 gap-6">
                {props.top}
                {props.transcriptError !== undefined && props.transcriptError !== null ? (
                  <Alert tone="warning" title={CHAT.transcriptError}>
                    {props.inspectHref !== undefined ? (
                      <ButtonLink to={props.inspectHref} size="sm" variant="ghost">
                        {CHAT.inspect}
                      </ButtonLink>
                    ) : null}
                  </Alert>
                ) : null}
                {hidden > 0 ? (
                  <span className="flex justify-center">
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      onClick={() => {
                        before.current = root?.scrollHeight ?? null;
                        setMounted((n) => n + MOUNTED_TURNS);
                      }}
                    >
                      {fill(CHAT.earlier, { n: Math.min(MOUNTED_TURNS, hidden) })}
                    </Button>
                  </span>
                ) : null}
                {visible.map((turn, index) => {
                  const absolute = hidden + index;
                  const isLast = absolute === lastIndex;
                  const isEnd = absolute === endIndex;
                  const seen = seenEnds.get(turn.start);
                  const outcome = isEnd
                    ? lastOutcome
                    : turnOutcome(turn, {
                        last: seen !== undefined,
                        running: false,
                        live: seen ?? null,
                        mode,
                        app: app(list[absolute + 1]),
                        reportUnfinished,
                      });
                  const view = (
                    <TurnView
                      turn={turn}
                      mode={mode}
                      links={links}
                      running={isLast && liveLast}
                      tailLive={!((pending || compaction !== null || retry !== null || hook !== null) && working)}
                      isLast={isEnd}
                      outcome={outcome}
                      endOutcome={isEnd && !endLive ? props.lastEnd?.outcome : undefined}
                      stopped={seen?.outcome === 'cancelled'}
                      asOfMs={props.asOfMs}
                      model={props.model ?? null}
                      folder={props.folder ?? null}
                      tempRoot={props.tempRoot ?? null}
                      offscreen={absolute < list.length - ALWAYS_PAINTED}
                      liveFrom={liveFrom}
                      shownText={shownText}
                      actionDisabledReason={props.actionDisabledReason}
                      canInstallAgent={props.canInstallAgent !== false}
                      onTurnAction={props.onTurnAction}
                      ui={props.ui}
                      uiAct={props.uiAct}
                      keptFor={isEnd ? (props.keptFor ?? null) : null}
                      unload={isEnd ? props.unload : undefined}
                      turnMarks={turnMarks?.get(turn.start)}
                      switches={switches.get(turn.start)}
                      askCalls={isLast ? props.askCalls : undefined}
                      rewind={props.rewind}
                      readOnlyDrafts={readOnlyDrafts}
                    />
                  );
                  return (
                    <Fragment key={turn.start}>
                      {insertsAt.get(turn.start)}
                      {view}
                    </Fragment>
                  );
                })}
                {placed !== null && placed.end.length > 0 ? (
                  <div className="grid min-w-0 gap-3" data-thread-end-marks="">
                    {placed.end.map((mark, n) => (
                      <MarkLine key={`mark-end-${n}`} mark={mark} temp={props.tempRoot ?? null} />
                    ))}
                  </div>
                ) : null}
                {props.card}
                {compaction !== null ? (
                  <CompactionRow
                    compaction={compaction}
                    requests={props.host?.requests ?? []}
                    conversationId={conversationId}
                    first={!shape.some((entry) => entry.kind === 'compaction')}
                    onStatus={props.onStatus}
                  />
                ) : null}
                {retry !== null ? (
                  <RetryRow entry={retry} requests={props.host?.requests ?? []} conversationId={conversationId} />
                ) : null}
                {hook !== null ? <HookRow key={hook.startedAt} hookRun={hook} onStatus={props.onStatus} /> : null}
                {recapWait !== null ? <RecapWaitRow since={recapWait.startedAt} onStatus={props.onStatus} /> : null}
                {pending ? (
                  <PendingRow
                    creating={props.creating === true}
                    continuing={running && continuingTurn(last, props.turn?.continues)}
                    turn={props.turn}
                    host={props.host}
                    model={props.model ?? null}
                    conversationId={conversationId}
                    quiet={quiet}
                    work={working}
                    since={waitSince}
                    pages={messagePages(last)}
                    modelSize={props.modelSize}
                    onStatus={props.onStatus}
                  />
                ) : null}
                {props.after}
              </div>
            </WakeReportsContext.Provider>
          </RulesContext.Provider>
        </AgentsContext.Provider>
      </RunsContext.Provider>
    </TaskLiveContext.Provider>
  );
  const tabConversationId = props.tabConversationId === undefined ? conversationId : props.tabConversationId;
  return (
    <PictureScope session={conversationId}>
      <ThreadConversationContext.Provider value={tabConversationId}>
        <RunsAtContext.Provider value={places}>
          <JumpContext.Provider value={threadJump}>
            <SubagentRowsContext.Provider value={subagentsById}>
              <RunHelpersContext.Provider value={helpersByRun}>
                <PdfContext.Provider value={threadPdf}>
                  <LoginEndsContext.Provider value={props.loginEnds ?? NO_LOGIN_ENDS}>
                    <GmailDraftsContext.Provider value={threadDrafts}>
                      <IMessageDraftsContext.Provider value={imessageThreadDrafts}>
                        <AboutContext.Provider value={props.about ?? NO_ABOUT}>{thread}</AboutContext.Provider>
                      </IMessageDraftsContext.Provider>
                    </GmailDraftsContext.Provider>
                  </LoginEndsContext.Provider>
                </PdfContext.Provider>
              </RunHelpersContext.Provider>
            </SubagentRowsContext.Provider>
          </JumpContext.Provider>
        </RunsAtContext.Provider>
      </ThreadConversationContext.Provider>
    </PictureScope>
  );
});

export function noticeKey(notice: ConversationNotice): string {
  return `${notice.code}:${notice.provider}`;
}

/** The notices to show, one per code and provider: danger first, then newest. */
export function noticeOrder(notices: readonly ConversationNotice[]): ConversationNotice[] {
  const seen = new Set<string>();
  const unique: Array<{ notice: ConversationNotice; at: number }> = [];
  notices.forEach((notice, at) => {
    const key = noticeKey(notice);
    if (seen.has(key)) return;
    seen.add(key);
    unique.push({ notice, at });
  });
  const rank = (notice: ConversationNotice): number => (notice.tone === 'danger' ? 0 : 1);
  unique.sort((a, b) => rank(a.notice) - rank(b.notice) || b.at - a.at);
  return unique.map((item) => item.notice);
}

function noticeText(notice: ConversationNotice): string {
  if (notice.code === 'key-printed') return fill(CHAT.keyPrinted, { provider: providerName(notice.provider) });
  if (notice.code === 'thinking-not-set') return CHAT.thinkingLevel.notSet;
  return notice.code === 'question-too-long' ? CHAT.ask.tooLong : CHAT.planMode.notice;
}

/** Codes that keep the alert: a step to take, and the notice stays for the conversation. */
const ALERT_CODES: ReadonlySet<ConversationNotice['code']> = new Set(['key-printed']);

/**
 * Conversation notices, pinned above the composer: one shows (danger first, then newest), the others behind "+n". A
 * printed key keeps its alert and stays; every other code is one line the person can close.
 */
export function ConversationNotices({
  notices,
  onClose,
}: {
  notices: readonly ConversationNotice[];
  onClose?: (notice: ConversationNotice) => void;
}): ReactElement | null {
  const ordered = noticeOrder(notices);
  const shown = ordered[0];
  if (shown === undefined) return null;
  const rest = ordered.slice(1);
  const more =
    rest.length === 0 ? undefined : (
      <NoticeMore
        text={fill(CHAT.notices.more, { n: rest.length })}
        label={fill(CHAT.notices.moreName, { n: rest.length })}
        notices={rest.map((notice) => ({ key: noticeKey(notice), tone: notice.tone, text: noticeText(notice) }))}
      />
    );
  if (ALERT_CODES.has(shown.code)) {
    return (
      <Alert tone={shown.tone} title={CHAT.keyPrintedTitle}>
        <span className="grid gap-2">
          <span>{noticeText(shown)}</span>
          <span className="flex items-center gap-1">
            <ButtonLink to="/providers" size="sm" variant="ghost">
              {CHAT.webSettings}
            </ButtonLink>
            {more}
          </span>
        </span>
      </Alert>
    );
  }
  return (
    <NoticeLine
      tone={shown.tone}
      text={noticeText(shown)}
      more={more}
      onClose={onClose === undefined ? undefined : { label: CHAT.notices.close, run: () => onClose(shown) }}
    />
  );
}
