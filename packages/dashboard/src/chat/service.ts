/**
 * Chat and Work for the Control Panel: the two agent hosts, the conversations they serve, the host and conversation
 * streams, and the route operations. mlx-node writes metadata only; conversation text is written by the agent into
 * its own home. Every failure a route returns is a typed code with fixed text.
 */

import { constants as fsConstants, existsSync, readdirSync, readFileSync } from 'node:fs';
import { chmod, lstat, mkdir, open, readdir, readFile, rm, stat } from 'node:fs/promises';
import { homedir, tmpdir, totalmem } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { MLX_AGENT_MIN_RELEASE } from '@mlx-node/agent/binary';
import {
  type CatalogBuild,
  catalogBuildsForHost,
  catalogBuildSlug,
  catalogBuildSupportedOnHost,
  catalogFitsMemory,
  type CatalogGpuInfo,
  catalogSupportedOnPlatform,
  catalogTargetForSlug,
  MODEL_CATALOG,
} from '@mlx-node/agent/catalog';
import { agentConfigDir } from '@mlx-node/agent/paths';
import {
  ggufSplitPartNames,
  ggufSplitPrefixPartNames,
  isGgufEngramName,
  parseGgufFileName,
  pickGgufEngramName,
} from '@mlx-node/lm/model-discovery';
import { levelsFor } from '@mlx-node/server/host/thinking-levels';

import { ContextPartsReader, type DiskContextParts } from '../agent-sessions/context-parts.js';
import { AgentSessionsReader, MAX_UPDATES_BYTES } from '../agent-sessions/reader.js';
import { isHidden } from '../agent-sessions/summary.js';
import { keptToolCallIds, type UpdateLine } from '../agent-sessions/transcript.js';
import type { SessionDetailResponse, TranscriptEntry } from '../agent-sessions/types.js';
import {
  deleteSession,
  renameSession,
  SessionWriteError,
  sweepTombstones,
  validateRenameTitle,
} from '../agent-sessions/writes.js';
import { ApiError } from '../api/errors.js';
import type { LiveEvent, RuntimeLive, RuntimeLiveModel } from '../live.js';
import type { ConversationFacts, NoticeTracker, RunFacts, WatchOrigin, WorkEnd } from '../notices/tracker.js';
import { PERSONAL_SUBJECT } from '../notices/types.js';
import { requestWords } from '../notices/words.js';
import type { LoginsSource } from '../onepassword/agent-logins.js';
import type {
  AccountsOn,
  PersonalAgentSource,
  RunHost,
  ThreadEvents,
  ThreadHost,
  ThreadPrompt,
} from '../personal/ports.js';
import type { AccountSource, PersonalState } from '../personal/types.js';
import type { ChatScope } from '../rpc/protocol.js';
import type { SessionInfoFacts } from './acp/messages.js';
import {
  AgentHost,
  AgentHostError,
  chatFailure,
  type AgentHostListener,
  type CreatedSession,
  type HostTimings,
  type LaunchResolution,
  type LoginAsk,
  type LoginAskAnswer,
  type McpClosed,
  type NoteDeny,
  type NowNote,
  type RewindHostEnd,
  type RewindPreview,
  type RuleDeny,
  type TurnResult,
} from './agent/agent-host.js';
import { findUserHooks } from './agent/auto.js';
import type { EndpointReader, InferenceEndpoint } from './agent/endpoint.js';
import { isDecisionModel, safeReader } from './agent/endpoint.js';
import { folderKey, NeverRules, neverNote } from './agent/never-rules.js';
import {
  HOST_START_FAMILIES,
  pdfToolBlocked,
  pdfToolShadowed,
  READ_PDF_WORKFLOW,
  readPdfCommand,
} from './agent/pdf-tool.js';
import type { PdfFacts } from './agent/permissions.js';
import { PersonalRuns } from './agent/personal-run.js';
import {
  ALLOW_ONCE_OPTION_ID,
  type ChatPromptSkills,
  GMAIL_SERVER_NAME,
  IMESSAGE_SERVER_NAME,
  REJECT_ONCE_OPTION_ID,
  skillBody,
} from './agent/profiles.js';
import { tempRoots, type AllowedRoot } from './agent/roots.js';
import { UNLOAD_MAX_MS, unloadModels } from './agent/select-model.js';
import { visibleText } from './agent/visible-text.js';
import { assertSendPaths, checkAttachFile, checkAttachFolder } from './attach-folder.js';
import {
  type AttachFileReply,
  type AttachFolderReply,
  attachmentView,
  type AttachmentInput,
  CHAT_PICTURES_MAX_BASE64,
  conversationImagesMax,
  diskPicturesRef,
  imageCount,
  isToolPdf,
  looksLikeNowNote,
  pdfToolId,
  type PdfStartBy,
  sentViews,
  storedPictureChars,
} from './attachment-rule.js';
import { autoCompactLimit, compactsAtPercent, sameAutoCompactLimits, withAutoCompactLimit } from './auto-compact.js';
import type { BrowserService } from './browser-host/service.js';
import {
  copyBrowserShotsAsync,
  type DeletingShotState,
  finishBrowserShotsDelete,
  listBrowserShotFiles,
  markBrowserShotsDeleting,
  pruneBrowserShots,
  removeBrowserShotSnapshot,
  snapshotBrowserShots,
  statBrowserShot,
  sweepDeletingBrowserShots,
  unmarkBrowserShotsDeleting,
  writeBrowserShot,
} from './browser-shots.js';
import { checkCommand } from './commands.js';
import { ComposerStore } from './composer-store.js';
import {
  ContextStore,
  measuredReply,
  recordMatches,
  recordParts,
  wireParts,
  type AgentParts,
  type ContextRecord,
  type ContextRecordParts,
} from './context-record.js';
import {
  compactedSummary,
  endCount,
  exactParts,
  newestTurn,
  readContextSizes,
  ThresholdReader,
  turnCall,
  type ExactParts,
  type TraceCall,
  type TurnQuery,
} from './context-sources.js';
import { Conversation, type ConversationSink, type HostView } from './conversation.js';
import { PermissionDraft } from './draft-mode.js';
import { withFileMarks } from './file-marks.js';
import type { GithubSource } from './github-account/source.js';
import type { GmailService } from './gmail-account/service.js';
import type { GmailState } from './gmail-account/types.js';
import { parseGmailResultText } from './gmail/result-text.js';
import type { IMessageService } from './imessage-account/service.js';
import type { IMessageRemoteControlTarget, IMessageState } from './imessage-account/types.js';
import { parseIMessageResultText } from './imessage/result-text.js';
import { readWorkIndexSync, writeWorkIndex, type WorkIndex } from './index-file.js';
import { readLastModelSync, writeLastModel } from './last-model.js';
import { type LiveAnswer, LivePictures } from './live-pictures.js';
import { readModelWindowsSync, writeModelWindows } from './model-windows.js';
import { personalAgentDirs, personalPaths, removeChatPromptHistory, writeFileAtomic, type ChatPaths } from './paths.js';
import { PdfStore, readPdfMeta, removePdf, removeSessionPdfs } from './pdf-store.js';
import {
  changedSettings,
  markOf,
  PermissionLog,
  safeId,
  settingsPrints,
  storedServer,
  type PermissionLine,
  type SettingsPlace,
  type SettingsPrints,
} from './permission-log.js';
import type { ProvidersService } from './providers/service.js';
import type { ProviderSource } from './providers/source.js';
import { ConversationQueue, QUEUE_FULL_MESSAGE, type QueueRow, type ThreadExtras } from './queue.js';
import { needleList, redactDeep, redactEntry, redactText } from './redact.js';
import { answerEnd, planFiles, rewindCounts, targetOf } from './rewind-target.js';
import { chatRouteError, folderNotMadeError, personalSessionError, routeError, workGitError } from './route-errors.js';
import {
  type AgentActionInput,
  checkAttachments,
  type CreateConversationInput,
  type InteractionAnswerInput,
  isSlashText,
  type PatchConversationInput,
  type PdfStageInput,
  PLAN_WORK_ONLY,
  type QueuePatchInput,
  type RewindInput,
  type WorkSettingsPatch,
} from './route-input.js';
import { defaultSkillsDir, readChatHelp, readChatSkill } from './skills/manifest.js';
import type { SourceGap } from './source-gap.js';
import { stepLevel } from './thinking-levels.js';
import { agentTitle, promptTitle, resolveTitle } from './titles.js';
import { typedOf } from './typed-words.js';
import {
  CHAT_MODES,
  CONTINUE_PROMPT,
  LISTED_MODES,
  type AgentModeState,
  type AgentWatchAnswer,
  type AppEnd,
  type PermissionMark,
  type PermissionMode,
  type ChatHostEvent,
  type ChatHostState,
  type ChatMode,
  type CompactOutcome,
  type ConversationContext,
  type ConversationEvent,
  type ConversationInfo,
  type CwdProblem,
  type GoalAction,
  type Interaction,
  type InteractionAnswerResult,
  type ListedMode,
  type LoginEnd,
  type ModelThinking,
  type NeverRulesResponse,
  type QueueHold,
  type RewindMode,
  type RewindPlan,
  type RunView,
  type SubagentMessageResult,
  type ThinkingLevel,
  type TurnOutcome,
  type WorkGit,
  type WorkSwitchReply,
} from './types.js';
import { ConversationUiFeed, type UiFenceRef } from './ui/feed.js';
import { type PassHold, UiPassRunner } from './ui/pass.js';
import { noUiRecords, type UiRecords, UiStateStore } from './ui/store.js';
import type { GenuiModule, UiDocs, UiEvent, UiInput, UiOp, UiPassAsk } from './ui/types.js';
import { type UploadChunk, type UploadReply, UploadStore } from './upload-store.js';
import { checkWorkFolder, cwdError, realFolder, resolveTempRoot, type WorkFolderRules } from './work-folder.js';
import {
  BRANCHES_SHOWN,
  GIT_DEPS,
  gitEnv,
  orderBranches,
  overlapCount,
  readRepo,
  repoKey,
  resolveGit,
  switchBranch,
  type GitDeps,
  type GitRead,
  type SwitchRun,
} from './work-git.js';
import { makeScratch, removeIfEmpty, ScratchFolders, scratchRoot, stampName, UPLOADS_FOLDER } from './work-scratch.js';
import { readWorkSettingsSync, type WorkSettings, writeWorkSettings } from './work-settings.js';

/** create: agent start + `session/new` + guard must fit in this, inside the RPC client's 30 s deadline. */
export const CREATE_BUDGET_MS = 20_000;
/** The host stream sends at most one `state` per this. */
export const STATE_COALESCE_MS = 100;
/** With nobody left to answer them for this long, open requests are denied. */
export const PAGE_GONE_MS = 60_000;
/** Session text routes wait this long at most for the Keychain before they redact with what is known. */
export const NEEDLES_WAIT_MS = 10_000;
/** A session start waits this long at most to learn whether its model takes images. */
const IMAGES_WAIT_MS = 2_000;

const MODE_RANK: Readonly<Record<PermissionMode, number>> = { ask: 0, auto: 1, bypass: 2 };

type AllowedMark = Extract<PermissionMark, { kind: 'allowed' }>;

/**
 * The Context panel's answer from the agent's facts (null: not loaded, or the read failed), the conversation's use,
 * whether that use is measured, the parts a matching context record kept, the parts of the agent's session folder and
 * the threshold no record kept. A measured use wins over the agent's. The system prompt and tools come from the agent,
 * else the record, else the folder; the summary from the newest compaction's own size (`compacted`), else the folder;
 * `exact`, the engine's sizes of the newest turn's final call, wins over all of them.
 */
export function conversationContext(
  info: SessionInfoFacts | null,
  stored: number | null,
  measured: boolean,
  kept: ContextRecordParts | null = null,
  disk: DiskContextParts | null = null,
  threshold: number | null = null,
  exact: ExactParts | null = null,
  compacted: number | null = null,
): ConversationContext {
  const live = recordParts(info);
  const agent = live ?? kept;
  const agents = live === null || info === null ? stored : (info.used ?? stored);
  let base: AgentParts | null = agent === null ? null : wireParts(agent);
  if (base === null && disk !== null && disk.system !== null && disk.tools !== null) {
    base = {
      systemTokens: disk.system,
      toolCount: disk.tools.count,
      toolTokens: disk.tools.tokens,
      autoCompactPercent: threshold,
    };
  }
  if (exact !== null && disk !== null) {
    const toolCount = exact.toolCount ?? base?.toolCount ?? disk.tools?.count ?? null;
    if (toolCount !== null) {
      return {
        used: exact.used,
        measured: true,
        parts: {
          systemTokens: exact.system,
          toolCount,
          toolTokens: exact.tools,
          autoCompactPercent: base === null ? threshold : base.autoCompactPercent,
          files: exact.files,
          summaryTokens: exact.summary,
          kinds: exact.kinds,
          counts: disk.counts,
          exact: true,
          ...(exact.bytesSplit ? { bytesSplit: true as const } : {}),
        },
      };
    }
  }
  return {
    used: measured && stored !== null ? stored : agents,
    measured,
    parts:
      base === null
        ? null
        : {
            ...base,
            files: disk?.files ?? null,
            summaryTokens: compacted ?? disk?.summary ?? null,
            kinds: disk?.kinds ?? null,
            counts: disk?.counts ?? null,
            exact: false,
          },
  };
}

const NO_CONVERSATION = 'No such conversation.';
/** The thread is one conversation to the user, so no session of it has a title of its own. */
const PERSONAL_TITLE = 'Personal';
const QUEUE_ROW_GONE = 'No such queued message.';
const STEER_WORK_ONLY = 'Send now is for Work conversations only.';
const GOAL_WORK_ONLY = 'A goal is for Work conversations only.';
const PDF_READ_WORK_ONLY = 'The PDF tool is for Work conversations only.';
const PDF_GONE = 'No such PDF.';
/** Ends of a turn after which the host starts a PDF read the model did not start. */
const HOST_START_OUTCOMES: ReadonlySet<TurnOutcome> = new Set(['completed', 'output-limit', 'tool-loop']);
const STEER_NOT_NOW = 'No answer takes it now. The message stays queued.';
const STEER_BUSY = 'The answer takes no message at this step.';
const STEER_LATE = 'The agent did not answer in time. The message stays queued.';
/** Trace rows reach the index a while after the turn ends: a miss inside this is read again. */
const JOIN_SETTLE_MS = 60_000;
const REWIND_CHANGED = 'The conversation changed. Open Rewind again.';
const REWIND_NOT_POINT = 'This message is not a rewind point.';
const REWIND_GOAL = 'A goal started after this message. Clear it first.';
const REWIND_CHAT_FILES = 'Chat rewinds the conversation only.';
const FORK_NOT_POINT = 'This message is not a fork point.';
const FORK_CHANGED = 'The conversation changed. Pick the message again.';
const FORK_RUNNING = 'A fork of this conversation is already running.';
const RECAP_RUNNING = 'A recap is being written. Wait for it.';
/** Lines one new conversation keeps while its create is in flight. */
const EARLY_LINES_MAX = 64;

/** A rewind the page was shown: the commit runs it only while the conversation is still as it was read. */
interface RewindHeld {
  token: string;
  /** The page's entry, and the time of that entry: the first one the rewind removes. */
  entry: number;
  from: number;
  target: number;
  tasks: string[];
  schedules: string[];
  runs: string[];
  /** Work: the agent's dry run the page was shown, paths as the agent sent them. */
  files: Extract<RewindPreview, { files: unknown }>['files'];
}

/**
 * Who a turn is: `local`, a press on this device, which gives the session back from a paired peer; `peer`, a paired
 * peer's (`AgentHost.peerLeads` from its start, and it asks 1Password nothing); `follow`, the app going on by itself
 * (a queued row, the PDF read after a turn), which is the peer's while a peer leads the session when it starts.
 */
type TurnBy = 'local' | 'peer' | 'follow';

/** What a message typed with `whenBusy: 'now'` became: sent to the running answer, queued, or a new answer. */
export type PromptReply = { turnId: string } | { queued: string; steer?: 'refused' | 'late' } | { steered: true };

/** What a message has beside its words and files: a message to Personal, or the hidden note of a view that sent it. */
type MessageExtras = Pick<QueueRow, 'thread' | 'uiNote' | 'uiEntry'>;

/** A check that failed when the queue's next row was due: its fixed sentence and its reason code. */
function blockedHold(error: unknown): QueueHold {
  const api = routeError('chat', error);
  return { why: 'blocked', reason: api.message, code: api.reason ?? null };
}

/**
 * A rewind plan of `entry` on the conversation as it was read: a prompt, a line or a cut since then changes it. It
 * names the entry, so a commit never runs the plan another window made of another message.
 */
function rewindToken(conversation: Conversation, entry: number): string {
  return `${conversation.baseVersion}:${conversation.shownEntries().length}:${entry}`;
}

/** The text of the newest answer, without its thoughts and calls. */
function answerText(entries: readonly TranscriptEntry[]): string {
  const parts: string[] = [];
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const entry = entries[i]!;
    if (entry.kind === 'user') break;
    if (entry.kind === 'assistant') parts.unshift(entry.text);
  }
  return parts.join('\n\n').trim();
}

/** What the host holds live for a conversation, for a page's `sync`. */
/** The transcript lists the schedule and no removal of it. */
function listsSchedule(entries: readonly TranscriptEntry[], scheduleId: string): boolean {
  return entries.some(
    (entry) => entry.kind === 'tool' && entry.schedule?.id === scheduleId && entry.schedule.endTs === undefined,
  );
}

function hostView(host: AgentHost, id: string): HostView {
  return {
    turn: host.turnState(id),
    interactions: host.openInteractions(id),
    compaction: host.compaction(id),
    hookRun: host.hookRun(id),
    recap: host.recapState(id),
    runs: host.runs(id),
    live: host.liveActivity(id),
    commands: host.commandsOf(id),
  };
}

/** A temp root as people type it: its last spelling. */
function typedTop(root: AllowedRoot | undefined): string | null {
  return root === undefined ? null : (root.spellings[root.spellings.length - 1] ?? root.top);
}

function modeChanged(): ApiError {
  return new ApiError('E_CONFLICT', 'The permission mode could not be changed.', 'mode-changed');
}

/**
 * A message with pictures or PDF pages is refused once the chat's stored ones and its own pass `maxBase64`, or the
 * images the chat holds and its own pass {@link conversationImagesMax} for the model's `family`.
 */
function checkPictureRoom(
  conversation: Conversation | null,
  attachments: readonly AttachmentInput[],
  family: string | null | undefined,
  maxBase64: number = CHAT_PICTURES_MAX_BASE64,
): void {
  const added = attachments.map(attachmentView);
  const images = imageCount(added);
  if (images === 0) return;
  const existing = conversation === null ? [] : conversation.userAttachments();
  if (storedPictureChars([...existing, ...added]) > maxBase64) {
    throw chatRouteError('pictures-full');
  }
  const held = conversation === null ? 0 : conversation.heldImages();
  if (held + images > conversationImagesMax(family)) throw chatRouteError('pictures-full');
}

/** The agent took the prompt and ran the turn to an end of its own: no Stop, no exit, no crash. */
function reachedAgent(result: TurnResult): boolean {
  const outcome = result.outcome;
  return (
    result.unsent !== true &&
    outcome !== undefined &&
    outcome !== 'cancelled' &&
    outcome !== 'interrupted' &&
    outcome !== 'agent-crashed' &&
    outcome !== 'no-model'
  );
}

/** How a turn's end counts for a notice. A start its send gate held back has no outcome and no failure. */
function workEndOf(result: TurnResult): WorkEnd {
  switch (result.outcome) {
    case undefined:
      return result.failure === undefined ? 'quiet' : 'failed';
    case 'completed':
      return 'completed';
    case 'cancelled':
    case 'denied':
    case 'interrupted':
    case 'hook-stopped':
      return 'quiet';
    default:
      return 'failed';
  }
}

function runFactsOf(run: RunView): RunFacts {
  const state = (): RunFacts['state'] => {
    if (run.live) return 'live';
    if (run.by === 'you') return 'stopped';
    if (run.by === 'engine') return 'broken';
    // A pause that no call of the agent made is the person's.
    if (run.status === 'user_paused') return run.by === null ? 'stopped' : 'over';
    return run.waiting ? 'stuck' : 'over';
  };
  return { id: run.runId, state: state() };
}

/** The computer that runs the engine: what the recommended build of a model depends on. */
export interface EngineHost {
  totalMemBytes: number;
  platform: NodeJS.Platform;
  gpu?: CatalogGpuInfo;
}

/** Where the agent binary comes from, for the host state and for each spawn. */
export interface AgentResolution {
  launch: LaunchResolution;
  source: string;
  tag: string | null;
}

export interface ChatServiceOptions {
  paths: ChatPaths;
  readEndpoint: EndpointReader;
  /** The size on disk of a model path. Default: the files on disk (every part of a split GGUF). */
  modelSize?: (path: string) => Promise<number | null>;
  resolveAgent: () => AgentResolution;
  /** A session's detail read from disk (the database worker's reader): both homes, origin tagged. */
  readSession: (id: string) => Promise<SessionDetailResponse | null>;
  /** The provider settings, keys and skill folders; the providers routes use the same instance. */
  providers: ProvidersService;
  live?: {
    subscribe(listener: (event: LiveEvent) => void): () => void;
    readNow(): Promise<RuntimeLive>;
    readLocalNow?(): Promise<RuntimeLive>;
  };
  /** Local-only inference telemetry reader (never remote-engine), used for Work memory budgeting and watchdog checks. */
  readLocalLive?: () => Promise<RuntimeLive | null>;
  clientVersion: string;
  /** How the agent starts the web tool server. Default: this Node binary and the server entry next to this file. */
  webServer?: { command: string; script: string };
  /** Gmail; without it Gmail reads as unavailable and no session gets `mlx_gmail`. */
  gmail?: GmailService;
  /** How the agent starts `mlx_gmail`. Default: the web server's command and the Gmail server entry next to this file. */
  gmailServer?: { command: string; script: string };
  /** iMessage; without it iMessage reads as unavailable and no session gets `mlx_imessage`. */
  imessage?: IMessageService;
  /** How the agent starts `mlx_imessage`. Default: the web server's command and the iMessage server entry next to this file. */
  imessageServer?: { command: string; script: string };
  /** GitHub; without it no session of Personal gets `mlx_github`. */
  github?: GithubSource;
  /** How the agent starts `mlx_github`. Default: the web server's command and the GitHub server entry next to this file. */
  githubServer?: { command: string; script: string };
  /** The desktop app's agent tabs; without it no session gets `mlx_browser`. */
  browser?: BrowserService;
  /** How the agent starts `mlx_browser`. Default: the web server's command and the browser server entry next to this file. */
  browserServer?: { command: string; script: string };
  /** The sign-in tools; without them no session gets `mlx_logins`. */
  logins?: LoginsSource;
  /** How the agent starts `mlx_logins`. Default: the web server's command and the logins server entry next to this file. */
  loginsServer?: { command: string; script: string };
  /** How the agent starts `mlx_personal`. Default: the web server's command and the Personal server entry next to this file. */
  personalServer?: { command: string; script: string };
  /** A session's detail from the agent home of Personal (the database worker's reader). Default: read in this process. */
  readPersonalSession?: (id: string) => Promise<SessionDetailResponse | null>;
  skillsDir?: string;
  /** Runs `mlx agent update`; without it the install action reports `failed`. */
  installAgent?: () => Promise<void>;
  extraCaCerts?: string;
  /** Work: the Control Panel environment. */
  baseEnv?: NodeJS.ProcessEnv;
  /** Work: the login shell's `PATH` (`resolveLoginPath`), started with the host; none outside the app. */
  workLoginPath?: Promise<string | null>;
  /**
   * The agent home of Work (default `agentConfigDir()`): `GROK_HOME` of the Work agent, the home its sessions are read
   * from, cold renames and the Work folder rule.
   */
  workAgentHome?: string;
  homeDir?: string;
  /** Work: the temp roots Auto covers beside the Work folder. Default: `/tmp` when `resolveTempRoot` accepts it. */
  tempRoots?: readonly AllowedRoot[];
  /** The computer that runs the engine. Default: this one, without a GPU reading. */
  /** Undefined while the facts of another computer are not known: then no build is recommended. */
  engineHost?: () => EngineHost | undefined;
  username?: string;
  pageGoneMs?: number;
  needlesWaitMs?: number;
  timings?: Partial<HostTimings>;
  createBudgetMs?: number;
  flushMs?: number;
  stateCoalesceMs?: number;
  unloadMaxMs?: number;
  /** Override for the per-chat base64 picture cap (default {@link CHAT_PICTURES_MAX_BASE64}). */
  maxPicturesBase64?: number;
  /** Override for the base64 of sent pictures kept across chats (default `LIVE_PICTURES_MAX_BASE64`). */
  maxLivePicturesBase64?: number;
  now?: () => number;
  /** How earlier Control Panel lives ended (MAIN's ledger), carried in the host state. */
  appEnds?: Promise<readonly AppEnd[]>;
  /**
   * Called when a turn starts or ends, when one goes on after its open request closed, and when the app begins or ends
   * building a view of an answer (the UI pass).
   */
  onBusyChange?: () => void;
  /** Hears what the person should know of each conversation, and which ones are on a screen. */
  notices?: NoticeTracker;
  /**
   * A device away from this computer can tell the person about an open request, so it waits for them with no window
   * too. {@link ChatService.reachChanged} says that the answer changed.
   */
  canReachPerson?: () => boolean;
  /** The engine's trace rows of one model in a time window (the database worker's); without it no row is read. */
  readTraceCalls?: (query: TurnQuery) => Promise<readonly TraceCall[] | null>;
  /** The server's per-session size files (`~/.mlx-node/metrics/context`); without it none is read or removed. */
  contextSizes?: string;
  /** Tests: how the branch tray finds and runs git. */
  gitDeps?: Partial<GitDeps>;
  /**
   * Loads the generated UI engine (`() => import('@mlx-node/genui')`), at most once. Without it, or after a failed
   * load, no page gets UI trees and views draw as code.
   */
  genui?: () => Promise<GenuiModule>;
}

/** A line of the generated UI's host log. */
function uiLog(message: string): void {
  console.error(`[genui] ${message}`);
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

const UI_REFUSALS = {
  'ui-stale': { code: 'E_CONFLICT', message: 'That view is not in the answer now.' },
  'ui-not-ready': { code: 'E_CONFLICT', message: 'That view is still being drawn.' },
  'bad-input': { code: 'E_BAD_REQUEST', message: 'That value does not fit the view.' },
  'ui-busy': { code: 'E_CONFLICT', message: 'That view is being built now.' },
} as const;

/** A refused view call: its API code, its fixed sentence, and the refusal as `reason`. */
function uiError(reason: keyof typeof UI_REFUSALS): ApiError {
  const { code, message } = UI_REFUSALS[reason];
  return new ApiError(code, message, reason);
}

function isTypedEntry(entry: TranscriptEntry): boolean {
  return entry.kind === 'user' && entry.continued !== true && entry.note !== true && entry.interjection !== true;
}

/** The index of the newest typed message: the entries after it are the newest answer. */
function lastTypedIndex(view: readonly TranscriptEntry[]): number {
  for (let i = view.length - 1; i >= 0; i--) if (isTypedEntry(view[i]!)) return i;
  return -1;
}

/** The view index where a fork at `entry` ends: the next typed message, or the end. */
function forkViewEnd(view: readonly TranscriptEntry[], entry: number): number {
  for (let i = entry + 1; i < view.length; i++) if (isTypedEntry(view[i]!)) return i;
  return view.length;
}

/** The web server entry: the built `server.js` when it exists, else the source bootstrap. */
export function webServerScript(): string {
  const built = new URL('./web/server.js', import.meta.url);
  if (existsSync(fileURLToPath(built))) return fileURLToPath(built);
  return fileURLToPath(new URL('./web/server-ts-bootstrap.ts', import.meta.url));
}

/** The Gmail server entry: the built `server.js` when it exists, else the source bootstrap. */
export function gmailServerScript(): string {
  const built = new URL('./gmail/server.js', import.meta.url);
  if (existsSync(fileURLToPath(built))) return fileURLToPath(built);
  return fileURLToPath(new URL('./gmail/server-ts-bootstrap.ts', import.meta.url));
}

/** The iMessage server entry: the built `server.js` when it exists, else the source bootstrap. */
export function imessageServerScript(): string {
  const built = new URL('./imessage/server.js', import.meta.url);
  if (existsSync(fileURLToPath(built))) return fileURLToPath(built);
  return fileURLToPath(new URL('./imessage/server-ts-bootstrap.ts', import.meta.url));
}

/** The GitHub server entry: the built `server.js` when it exists, else the source bootstrap. */
export function githubServerScript(): string {
  const built = new URL('./github/server.js', import.meta.url);
  if (existsSync(fileURLToPath(built))) return fileURLToPath(built);
  return fileURLToPath(new URL('./github/server-ts-bootstrap.ts', import.meta.url));
}

/** The browser server entry: the built `server.js` when it exists, else the source bootstrap. */
export function browserServerScript(): string {
  const built = new URL('./browser/server.js', import.meta.url);
  if (existsSync(fileURLToPath(built))) return fileURLToPath(built);
  return fileURLToPath(new URL('./browser/server-ts-bootstrap.ts', import.meta.url));
}

/** The sign-in server entry: the built `server.js` when it exists, else the source bootstrap. */
export function loginsServerScript(): string {
  const built = new URL('./logins/server.js', import.meta.url);
  if (existsSync(fileURLToPath(built))) return fileURLToPath(built);
  return fileURLToPath(new URL('./logins/server-ts-bootstrap.ts', import.meta.url));
}

/** The Personal server entry: the built `server.js` when it exists, else the source bootstrap. */
export function personalServerScript(): string {
  const built = new URL('./personal/server.js', import.meta.url);
  if (existsSync(fileURLToPath(built))) return fileURLToPath(built);
  return fileURLToPath(new URL('./personal/server-ts-bootstrap.ts', import.meta.url));
}

/** What the rest of Personal gives the chat service ({@link ChatService.attachPersonal}). */
export interface PersonalSide {
  agent: PersonalAgentSource;
  events: ThreadEvents;
  /** For a host stream that starts; each change comes by {@link ChatService.personalChanged}. */
  state(): PersonalState;
  /** Optional prompt entry for iMessage remote control targeting Personal. */
  prompt?(text: string): Promise<{ conversationId: string; reply: PromptReply }>;
}

const GMAIL_UNAVAILABLE: GmailState = {
  status: 'unavailable',
  accounts: [],
  askBeforeWeb: true,
  signIn: null,
  lastSignIn: null,
  cleanupPending: false,
  sendsEnded: 0,
};

const IMESSAGE_UNAVAILABLE: IMessageState = {
  status: 'unavailable',
  unavailableReason: 'not-macos',
  permissions: {
    fullDiskAccess: 'unavailable',
    automation: 'unavailable',
    contacts: 'unavailable',
    messagesAppRunning: false,
    contactsViaAddressBook: false,
    checkedAt: 0,
  },
  useInChat: false,
  useInWork: false,
  useInPersonal: false,
  askBeforeWeb: true,
  sync: {
    chatCount: 0,
    messageCount: 0,
    contactCount: 0,
    lastRowId: 0,
    lastSyncAt: null,
    watching: false,
    lastError: null,
  },
  remoteControl: {
    enabled: false,
    mode: 'self-only',
    selfChatGuid: null,
    allowedHandles: [],
    triggerPrefix: '/ai',
    debounceMs: 2_000,
    targetAgent: 'chat',
  },
  detectedSelfChats: [],
  sendsEnded: 0,
};

function extractLastAssistantText(entries: readonly TranscriptEntry[]): string | null {
  let start = 0;
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i]!;
    if (entry.kind === 'user' && entry.note !== true && entry.continued !== true) {
      start = i + 1;
      break;
    }
  }
  const parts: string[] = [];
  for (let i = start; i < entries.length; i++) {
    const entry = entries[i]!;
    if (entry.kind === 'assistant' && entry.text.trim() !== '') {
      parts.push(entry.text.trim());
    }
  }
  return parts.length > 0 ? parts.join('\n\n') : null;
}

const IMESSAGE_SEND_TOOL_NAME = 'mlx_imessage__send_message';
const IMESSAGE_ATTACHMENT_INPUT_KEYS = ['attachment_path', 'attachmentPath', 'attachment'] as const;
const RECENT_QUEUED_OUTCOMES_MAX = 128;
/** Bounded wait for a cancelled remote-control turn to settle before releasing the chat lane for follow-ups. */
const REMOTE_CANCEL_SETTLE_MS = 8_000;

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Reads persisted external remote-control conversation IDs (`{ v: 1, ids: string[] }`), ignoring missing files. */
function readIsolatedExternalSync(path: string): string[] {
  let text: string;
  try {
    text = readFileSync(path, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
    return [];
  }
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return [];
  }
  if (!isPlainRecord(raw) || raw.v !== 1 || !Array.isArray(raw.ids)) return [];
  const out: string[] = [];
  for (const item of raw.ids) {
    if (typeof item === 'string' && item !== '') out.push(item);
  }
  return out;
}

/**
 * Extracts `attachment_path` / `attachmentPath` from a stored `mlx_imessage__send_message` tool call's raw JSON input
 * using the exact same alias rules as `imessage/tools.ts`, without regular expressions.
 */
function extractIMessageSendInputAttachment(
  name: string,
  rawInput: string | undefined,
): { isSendMessage: boolean; attachmentPath: string | null; parsed: boolean; conflict: boolean } {
  const isDirectName = name === IMESSAGE_SEND_TOOL_NAME || name === 'send_message';
  if (!isDirectName && name !== 'use_tool') {
    return { isSendMessage: false, attachmentPath: null, parsed: false, conflict: false };
  }
  if (rawInput === undefined || rawInput.trim() === '') {
    return { isSendMessage: isDirectName, attachmentPath: null, parsed: false, conflict: false };
  }

  let raw: unknown;
  try {
    raw = JSON.parse(rawInput);
  } catch {
    if (name === 'use_tool') {
      return {
        isSendMessage: rawInput.includes(`"${IMESSAGE_SEND_TOOL_NAME}"`),
        attachmentPath: null,
        parsed: false,
        conflict: false,
      };
    }
    return { isSendMessage: isDirectName, attachmentPath: null, parsed: false, conflict: false };
  }

  if (!isPlainRecord(raw)) {
    return { isSendMessage: isDirectName, attachmentPath: null, parsed: false, conflict: false };
  }

  let toolArgs: Record<string, unknown> | null = null;
  if (name === 'use_tool') {
    if (raw.tool_name !== IMESSAGE_SEND_TOOL_NAME) {
      return { isSendMessage: false, attachmentPath: null, parsed: false, conflict: false };
    }
    const inner = raw.tool_input;
    if (typeof inner === 'string') {
      try {
        const parsedInner: unknown = JSON.parse(inner);
        if (isPlainRecord(parsedInner)) toolArgs = parsedInner;
      } catch {
        return { isSendMessage: true, attachmentPath: null, parsed: false, conflict: false };
      }
    } else if (isPlainRecord(inner)) {
      toolArgs = inner;
    } else {
      return { isSendMessage: true, attachmentPath: null, parsed: false, conflict: false };
    }
  } else if (raw.variant === 'MCPTool' || (raw.tool_name !== undefined && raw.tool_input !== undefined)) {
    if (raw.tool_name !== undefined && raw.tool_name !== IMESSAGE_SEND_TOOL_NAME && raw.tool_name !== 'send_message') {
      return { isSendMessage: false, attachmentPath: null, parsed: false, conflict: false };
    }
    const inner = raw.tool_input;
    if (typeof inner === 'string') {
      try {
        const parsedInner: unknown = JSON.parse(inner);
        if (isPlainRecord(parsedInner)) toolArgs = parsedInner;
      } catch {
        return { isSendMessage: true, attachmentPath: null, parsed: false, conflict: false };
      }
    } else if (isPlainRecord(inner)) {
      toolArgs = inner;
    } else {
      return { isSendMessage: true, attachmentPath: null, parsed: false, conflict: false };
    }
  } else {
    toolArgs = raw;
  }

  if (toolArgs === null) {
    return { isSendMessage: true, attachmentPath: null, parsed: false, conflict: false };
  }

  let firstDefined: string | null | undefined = undefined;
  let seenNonEmpty: string | null = null;
  let conflict = false;
  for (const key of IMESSAGE_ATTACHMENT_INPUT_KEYS) {
    if (!Object.hasOwn(toolArgs, key) || toolArgs[key] === undefined || toolArgs[key] === null) continue;
    const rawVal = toolArgs[key];
    if (typeof rawVal !== 'string' || rawVal.includes('\0') || rawVal.includes('\n') || rawVal.includes('\r')) {
      conflict = true;
      continue;
    }
    const trimmed = rawVal.trim();
    const parsed = trimmed === '' ? null : trimmed;
    if (firstDefined === undefined) firstDefined = parsed;
    if (parsed !== null) {
      if (seenNonEmpty !== null && seenNonEmpty !== parsed) conflict = true;
      else seenNonEmpty = parsed;
    }
  }
  return { isSendMessage: true, attachmentPath: firstDefined ?? null, parsed: true, conflict };
}

function epochOf(iso: string): number {
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : 0;
}

interface PendingAttach {
  cancelled: boolean;
  detach: (() => void) | null;
}

export class ChatService {
  private readonly opts: ChatServiceOptions;
  private readonly now: () => number;
  private readonly readEndpoint: EndpointReader;
  private readonly providers: ProviderSource;
  private readonly hosts: Record<ChatMode, AgentHost>;
  private readonly chatReader: AgentSessionsReader;
  private readonly workReader: AgentSessionsReader;
  private readonly personalReader: AgentSessionsReader;
  /** The rest of Personal; null until it is attached, and no session of Personal starts before that. */
  private personal: PersonalSide | null = null;
  /** The live session, as Personal said it last. */
  private threadId: string | null = null;
  /** The live conversation of Personal. */
  readonly threadHost: ThreadHost;
  /** The hidden background runs of Personal. */
  readonly runHost: RunHost;
  /** Sessions of the thread whose agent got a message of the user: the first one carries more. */
  private readonly threadStarted = new Set<string>();
  /** The messages of Personal on their way to the agent, by turn. */
  private readonly threadPrompts = new Map<string, ThreadPrompt>();
  /** The tokens each session of the thread held at its newest answer's end. */
  private readonly threadUsed = new Map<string, number>();
  /** The answer whose end no notice told yet: when it began, and how it ended once it did. */
  private threadAnswer: { startedAt: number; end: WorkEnd | null } | null = null;
  /** Models that Personal had loaded and no chat used since: a new chat does not start on one for that. */
  private readonly personalModels = new Set<string>();
  /** The model a new chat starts on, as the last host state said. */
  private startModel: string | null = null;
  /** {@link workSessionDir}'s finds, by session id. */
  private readonly workDirs = new Map<string, string>();
  /** The folder rule of Work; what else looks into a folder for the user keeps to it too. */
  readonly folderRules: WorkFolderRules;
  /** The temp roots Auto covers beside the Work folder. */
  private readonly tempRoots: readonly AllowedRoot[];
  private indexChain: Promise<void> = Promise.resolve();
  private pageGoneTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly conversations = new Map<string, Conversation>();
  /**
   * Conversations `create` made whose turns have never reached the agent: the stored list hides them until the agent
   * stores a prompt.
   */
  private readonly unstored = new Set<string>();
  private readonly resolving = new Map<string, Promise<Conversation | null>>();
  /** Conversations a delete holds: no prompt, rename or model change starts while the delete awaits. */
  private readonly deleting = new Set<string>();
  /** Conversations running or finalizing a rewind: blocks queue drains and new turns until `rewindEnded` finishes. */
  private readonly rewinding = new Set<string>();
  /** Fork targets whose post-fork finalization (sidecar copy / index write) is in flight: blocks delete races. */
  private readonly forking = new Set<string>();
  /** Fork sources protected from concurrent rewind/delete/drain while `host.fork` + sidecar copy run (refcounted). */
  private readonly forkSources = new Map<string, number>();
  /**
   * Work: the turn whose message asked for plan mode while the agent was not in it, and the mode moves the
   * conversation had then. A turn that reached the agent and ends with no move: the agent has no plan mode.
   */
  private readonly planAsked = new Map<string, { turnId: string; moves: number }>();
  private readonly hostSinks = new Set<(event: ChatHostEvent) => void>();
  private readonly chatSkillOk: boolean;
  private readonly webSkill: string | null;
  private install: ChatHostState['agent']['install'] = 'idle';
  private inferenceToken: string | null = null;
  private stateTimer: ReturnType<typeof setTimeout> | null = null;
  private liveOff: (() => void) | null = null;
  /** Sizes on disk by model path, for the engine process `sizesPid`: another process may see other files. */
  private readonly sizes = new Map<string, Promise<number | null>>();
  private sizesPid: number | null = null;
  /** The window per model from the last list an agent process gave; on disk, as no agent runs after an idle stop. */
  private readonly windows: Map<string, number>;
  private windowsWrite: Promise<void> = Promise.resolve();
  /** The thinking levels per model from the last list an agent process gave; memory only. */
  private readonly levels = new Map<string, ModelThinking | null>();
  /**
   * Whether each served model takes images, with the number of the read that said it: a browser call's screenshot
   * check. A read that began before another never writes over that one's answer.
   */
  private readonly modelImages = new Map<string, { images: boolean; read: number }>();
  private imagesReads = 0;
  /** The last unload: a heartbeat of that engine written before `at` still names the models it dropped. */
  private unloaded: { pid: number; names: ReadonlySet<string>; at: number } | null = null;
  /** The model of the last message that reached the agent, in either mode (`last-model.json`). */
  private sentModel: string | null;
  private sentAt = 0;
  private sentModelWrite: Promise<unknown> = Promise.resolve();
  /** The models of the messages on their way to the agent, by turn, oldest first. */
  private readonly sendingModels = new Map<string, string>();
  private closed = false;
  /** Work conversations not in Ask, with their mode. Memory only: never read from any file. */
  private readonly permissionModes = new Map<string, 'auto' | 'bypass'>();
  /** Goes up at each move down: a move up that was sent before it is refused at its next check. */
  private readonly permissionEpoch = new Map<string, number>();
  /** The targets of the moves up sent and not yet settled, per conversation. */
  private readonly raising = new Map<string, PermissionMode[]>();
  /** The mode of the last mode line this run wrote: the `from` of the next one. */
  private readonly logged = new Map<string, PermissionMode>();
  /** Per conversation not in Ask: the settings print the next check compares with. */
  private readonly settingsBase = new Map<string, SettingsPrints>();
  private readonly permissionLog: PermissionLog;
  /** Work: the never-allow rules of every Work folder, read once. */
  private readonly never: NeverRules;
  /** The queues that hold rows or a hold, by conversation; read from the composer store once per app run. */
  private readonly queues = new Map<string, ConversationQueue>();
  private readonly composerStore: ComposerStore;
  private readonly contextStore: ContextStore;
  private readonly contextParts = new ContextPartsReader();
  private readonly thresholds = new ThresholdReader();
  /** Chat session folders the reader found, by session id; they never move. */
  private readonly chatDirs = new Map<string, string>();
  /** The newest prompt whose trace rows did not check out, by conversation: they are not read again. */
  private readonly joinMisses = new Map<string, string>();
  /** The final call of each conversation's newest turn whose rows checked out, by that turn's prompt id. */
  private readonly turnCalls = new Map<string, { promptId: string; call: TraceCall }>();
  /** The last rewind plan per conversation, until its commit or the next plan. */
  private readonly rewindPlans = new Map<string, RewindHeld>();
  /** Conversations whose drain checks a row now; `again`: a drain was asked for meanwhile, `user` by Send next. */
  private readonly draining = new Map<string, { again: boolean; user: boolean }>();
  /** `create` calls in flight, and the lines of a new session the service does not hold yet, by session id. */
  private creates = 0;
  private readonly early = new Map<string, UpdateLine[]>();
  /** Moves up, and the record of every move, one at a time. */
  private permissionChain: Promise<unknown> = Promise.resolve();
  /** The mode picked on the New Work screen, before its conversation exists. */
  private readonly draft = new PermissionDraft(() => this.workSettings.defaultPermissionMode);
  private readonly home: string;
  private readonly workHome: string;
  /** Where Work without a folder makes each conversation's own folder. */
  private readonly scratch: string;
  /** The folders Work without a folder made: only these are marked and removed. */
  private readonly scratchFolders: ScratchFolders;
  /** The folders a create or a fork is opening, with how many: a delete keeps them. */
  private readonly opening = new Map<string, number>();
  /** The folders of forks past their soft deadline, by origin: held until the late copy landed. */
  private readonly lateForkFolders = new Map<string, string[]>();
  /** Screenshot snapshot folder names for forks past their soft deadline, FIFO by origin (null when none existed). */
  private readonly lateForkSnapshots = new Map<string, Array<string | null>>();
  /** The view state each fork past its soft deadline keeps, FIFO by origin as {@link lateForkSnapshots}. */
  private readonly lateForkUi = new Map<string, Array<Promise<UiRecords>>>();
  /** Read once at start; a failed read is no ends. */
  private readonly appEnds: Promise<readonly AppEnd[]>;
  /** The app-wide Work settings: read once at start, then each save. */
  private workSettings: WorkSettings;
  /** Saves of the Work settings, one at a time. */
  private workSettingsChain: Promise<unknown> = Promise.resolve();
  /** What `work-settings.json` holds: a move down of the default is in `workSettings` before it is written. */
  private savedWorkSettings: WorkSettings;
  /** Each request that names the default adds 1: a raise of the default that waited is refused when it changed. */
  private defaultEpoch = 0;
  /** Each request that names `claudeCode` adds 1: an older save never puts its value back into memory. */
  private claudeCodeEpoch = 0;
  /** Each request that names `maxAnswerTokens` adds 1: an older save never puts its value back into memory. */
  private maxAnswerTokensEpoch = 0;
  private readonly gitDeps: GitDeps;
  /** The git binary found, kept for the app run; a miss is looked for again at the next read. */
  private gitBin: string | null = null;
  private gitFinding: Promise<string | null> | null = null;
  /** One chain of git commands per work tree (`repoKey`, folded): reads and switches never overlap. */
  private readonly gitChains = new Map<string, Promise<unknown>>();
  /** The work tree tops where `git switch` runs now: no Work conversation starts or sends in them. */
  private readonly switching: string[] = [];
  /** The page files of the PDF tool while the page sends them. */
  private readonly pdfStore: PdfStore;
  private readonly uploads: UploadStore;
  /** Work, before its first agent start: whether no file of the person's holds a PDF tool name (read once). */
  private pdfToolChecked: Promise<boolean> | null = null;
  /**
   * The host's own start of a PDF read, the newest by conversation, from the turn `turnId` that sent the PDF: the turn
   * it started, null when it started none.
   */
  private readonly hostStarts = new Map<
    string,
    { pdf: string; turnId: string; started: Promise<{ turnId: string } | null> }
  >();
  /** The pictures of the messages sent in this app run, while a view shows them. */
  private readonly livePictures: LivePictures;
  /** Decoded byte sizes of sidecar browser screenshots written in this app run, by conversation then tool call id. */
  private readonly shotSizes = new Map<string, Map<string, number>>();
  /** The generated UI engine, loaded once; null with no loader or after a failed load. */
  private genuiLoad: Promise<GenuiModule | null> | null = null;
  /** The UI feed of each conversation that has one (or had one: a closed feed is built again on the next need). */
  private readonly uiFeeds = new Map<string, ConversationUiFeed>();
  private readonly uiBuilding = new Map<string, Promise<ConversationUiFeed | null>>();
  private readonly uiStore: UiStateStore;
  private readonly uiPasses: UiPassRunner;
  /** iMessage remote control: `<self|ext>:<chat.guid>` -> Chat conversationId. */
  private readonly remoteControlChats = new Map<string, string>();
  /** External (non-self-chat) iMessage remote-control conversations that must NEVER attach private host tools. */
  private readonly isolatedExternalConversations = new Set<string>();
  /** Serializes atomic writes to `paths.imessageIsolated`. */
  private isolatedExternalWrite: Promise<void> = Promise.resolve();
  /** Waiters notified when a specific queued row starts its turn or is removed/cancelled. */
  private readonly queuedTurnWaiters = new Map<string, (outcome: { turnId: string } | { cancelled: true }) => void>();
  /** Bounded cache of recent queued-row outcomes so fast dequeue races before registration are still correlated. */
  private readonly recentQueuedOutcomes = new Map<string, { turnId: string } | { cancelled: true }>();
  /** Queued row IDs aborted while starting/preparing so if `notSent` restores them, they are immediately removed. */
  private readonly abortedQueuedRows = new Set<string>();
  /** Queued row IDs created by `runIMessageRemotePrompt` so unsent/stopped remote rows are purged immediately. */
  private readonly remoteQueuedRows = new Set<string>();

  constructor(options: ChatServiceOptions) {
    this.opts = options;
    this.livePictures = new LivePictures((id, ref) => this.pictureDiskRef(id, ref), options.maxLivePicturesBase64);
    this.gitDeps = { ...GIT_DEPS, ...options.gitDeps };
    this.windows = readModelWindowsSync(options.paths.modelWindows);
    this.sentModel = readLastModelSync(options.paths.lastModel);
    this.workSettings = readWorkSettingsSync(options.paths.workSettings);
    this.savedWorkSettings = { ...this.workSettings };
    for (const id of readIsolatedExternalSync(options.paths.imessageIsolated)) {
      this.isolatedExternalConversations.add(id);
    }
    this.appEnds = (options.appEnds ?? Promise.resolve([])).catch(() => []);
    this.now = options.now ?? Date.now;
    this.pdfStore = new PdfStore(options.paths.pdfStage, this.now);
    void this.pdfStore.sweep().catch(() => {});
    this.uiStore = new UiStateStore(options.paths.uiState, uiLog);
    this.uiPasses = new UiPassRunner({
      hold: (id) => this.passHold(id),
      target: async () => {
        const endpoint = await this.endpoint();
        return endpoint === null ? null : { url: endpoint.url, token: endpoint.token };
      },
      model: (id) => this.conversations.get(id)?.info.modelId ?? null,
      busy: (id) => this.uiPassWaits(id),
      needles: () => needleList(this.needles()),
      onWork: () => this.busyChanged(),
      now: () => this.now(),
      log: uiLog,
    });
    this.readEndpoint = safeReader(options.readEndpoint);
    this.providers = options.providers;
    options.providers.attach({
      changed: () => {
        for (const mode of CHAT_MODES) this.hosts[mode].markStale();
        this.scheduleState();
      },
      keysChanged: () => {
        // A transcript seeded while the Keychain had not answered was sent with this key in clear.
        for (const conversation of this.conversations.values()) {
          if (conversation.listeners === 0) continue;
          const host = this.hosts[conversation.info.mode];
          const id = conversation.info.id;
          conversation.resync(hostView(host, id));
        }
      },
      applyPending: () =>
        CHAT_MODES.some((mode) => {
          const state = this.hosts[mode].modeState();
          return state.stale && (state.turnsInFlight > 0 || state.background > 0 || state.tasks > 0);
        }),
    });
    options.gmail?.attach({
      servedChanged: (modes) => this.servedMoved(modes),
      stateChanged: () => {
        this.hosts.work.syncWebGuard();
        this.scheduleState();
      },
      mailRead: (key, mode) => {
        if (mode === 'personal') return this.hosts.personal.readsAccount(key, true);
        const chatOk = this.hosts.chat.markMailReadByKey(key);
        const workOk = this.hosts.work.markMailReadByKey(key);
        return chatOk && workOk;
      },
      forks: () => {
        const parents = new Map<string, string | null>();
        for (const reader of [this.chatReader, this.workReader]) {
          for (const [id, { summary }] of reader.scan().sessions)
            parents.set(id, isHidden(summary) ? null : summary.parentSessionId);
        }
        return { parents, forking: [...this.lateForkSnapshots.keys()] };
      },
    });
    options.imessage?.attach({
      servedChanged: (modes) => this.servedMoved(modes),
      stateChanged: () => {
        this.hosts.work.syncWebGuard();
        this.scheduleState();
      },
      privateRead: (key, mode) => {
        if (mode === 'personal') return this.hosts.personal.readsAccount(key, true);
        const chatOk = this.hosts.chat.markIMessageReadByKey(key);
        const workOk = this.hosts.work.markIMessageReadByKey(key);
        return chatOk && workOk;
      },
      forks: () => {
        const parents = new Map<string, string | null>();
        for (const reader of [this.chatReader, this.workReader]) {
          for (const [id, { summary }] of reader.scan().sessions)
            parents.set(id, isHidden(summary) ? null : summary.parentSessionId);
        }
        return { parents, forking: [...this.lateForkSnapshots.keys()] };
      },
      verifyDraft: (conversationId, callId) => this.verifyIMessageDraft(conversationId, callId),
      runRemotePrompt: (input) => this.runIMessageRemotePrompt(input),
    });
    options.github?.attach({
      servedChanged: (modes) => this.servedMoved(modes),
      stateChanged: () => {},
      privateRead: (key) => this.hosts.personal.readsAccount(key, true),
      textRead: (key) => this.hosts.personal.readsAccount(key, false),
    });
    options.logins?.attach({
      servedChanged: () => {
        this.hosts.chat.markStale();
        this.hosts.work.markStale();
        this.scheduleState();
      },
    });
    const skillsDir = options.skillsDir ?? defaultSkillsDir();
    let chatSkills: ChatPromptSkills | undefined;
    try {
      chatSkills = { help: readChatHelp(skillsDir), web: readChatSkill(skillsDir) };
    } catch {
      chatSkills = undefined;
    }
    this.chatSkillOk = chatSkills !== undefined;
    this.webSkill = chatSkills === undefined ? null : skillBody(chatSkills.web).trimEnd();
    this.chatReader = new AgentSessionsReader({
      agentHome: options.paths.chatAgent,
      origin: 'chat',
      browserShotsDir: options.paths.browserShots,
    });
    const home = options.homeDir ?? homedir();
    const workHome = options.workAgentHome ?? agentConfigDir();
    this.home = home;
    this.workHome = workHome;
    this.scratch = scratchRoot(home);
    this.scratchFolders = new ScratchFolders(options.paths.scratchFolders);
    this.uploads = new UploadStore(options.paths.uploadStage, join(this.scratch, UPLOADS_FOLDER), this.now);
    void this.uploads.sweep().catch(() => {});
    this.permissionLog = new PermissionLog(options.paths.permissionLog);
    this.never = new NeverRules(options.paths.neverAllow, { now: this.now });
    this.composerStore = new ComposerStore(options.paths.composer);
    this.contextStore = new ContextStore(options.paths.context);
    const appTemps = [tmpdir(), (options.baseEnv ?? process.env).TMPDIR].filter(
      (t): t is string => t !== undefined && t !== '',
    );
    this.tempRoots = options.tempRoots ?? resolveTempRoot('/tmp', home, appTemps);
    this.workReader = new AgentSessionsReader({ agentHome: workHome, browserShotsDir: options.paths.browserShots });
    const ownPaths = personalPaths(options.paths);
    this.personalReader = new AgentSessionsReader({ agentHome: ownPaths.chatAgent, origin: 'personal' });
    sweepTombstones(this.chatReader.sessionsRoot, options.paths.browserShots);
    sweepTombstones(this.workReader.sessionsRoot, options.paths.browserShots);
    let diskSessions: { dirs: Set<string>; complete: boolean } | null = null;
    sweepDeletingBrowserShots(options.paths.browserShots, (conv): DeletingShotState => {
      if (diskSessions === null) {
        const chat = scanSessionDirs(this.chatReader.sessionsRoot);
        const work = scanSessionDirs(this.workReader.sessionsRoot);
        const dirs = new Set<string>(chat.dirs);
        for (const id of work.dirs) dirs.add(id);
        diskSessions = { dirs, complete: chat.complete && work.complete };
      }
      if (diskSessions.dirs.has(conv)) return 'live';
      return diskSessions.complete ? 'deleted' : 'unknown';
    });
    this.folderRules = {
      home,
      refused: [
        options.paths.root,
        join(home, '.mlx-node'),
        workHome,
        join(home, '.mlx-agent'),
        join(home, 'Library', 'Keychains'),
      ],
    };
    const common = {
      paths: options.paths,
      agentHome: workHome,
      resolveLaunch: () => this.opts.resolveAgent().launch,
      readEndpoint: this.readEndpoint,
      perfMetricsOf: (id: string) => this.conversations.get(id)?.info.perfMetrics === true,
      providers: this.providers,
      clientVersion: options.clientVersion,
      homeDir: options.homeDir,
      now: this.now,
      timings: options.timings,
      needles: () => this.needles(),
      gmail: options.gmail,
      gmailServer: options.gmailServer ?? {
        command: (options.webServer ?? { command: process.execPath }).command,
        script: gmailServerScript(),
      },
      imessage: options.imessage,
      imessageServer: options.imessageServer ?? {
        command: (options.webServer ?? { command: process.execPath }).command,
        script: imessageServerScript(),
      },
      github: options.github,
      githubServer: options.githubServer ?? {
        command: (options.webServer ?? { command: process.execPath }).command,
        script: githubServerScript(),
      },
      isIsolatedExternal: (id: string) => this.isolatedExternalConversations.has(id),
      browser: options.browser,
      browserServer: options.browserServer ?? {
        command: (options.webServer ?? { command: process.execPath }).command,
        script: browserServerScript(),
      },
      modelImages: (modelId: string) => this.servedImages(modelId),
      logins: options.logins,
      loginsServer: options.loginsServer ?? {
        command: (options.webServer ?? { command: process.execPath }).command,
        script: loginsServerScript(),
      },
    };
    const live = options.live;
    const readLocalLive: (() => Promise<RuntimeLive | null>) | undefined =
      options.readLocalLive !== undefined
        ? options.readLocalLive
        : live !== undefined
          ? async () => {
              try {
                return await (live.readLocalNow?.() ?? live.readNow());
              } catch {
                return null;
              }
            }
          : undefined;
    this.hosts = {
      chat: new AgentHost({
        ...common,
        mode: 'chat',
        chatSkills,
        webServer: options.webServer ?? { command: process.execPath, script: webServerScript() },
        extraCaCerts: options.extraCaCerts,
        username: options.username,
        maxAnswerTokens: () => this.workSettings.maxAnswerTokens,
        autoCompactTokens: () => this.workSettings.autoCompactTokens,
        sessionDir: (id) => this.sessionDir('chat', id),
        listener: this.listenerFor('chat'),
      }),
      work: new AgentHost({
        ...common,
        mode: 'work',
        webServer: options.webServer ?? { command: process.execPath, script: webServerScript() },
        extraCaCerts: options.extraCaCerts,
        baseEnv: options.baseEnv,
        loginPath: options.workLoginPath,
        claudeCode: () => this.workSettings.claudeCode,
        maxAnswerTokens: () => this.workSettings.maxAnswerTokens,
        autoCompactTokens: () => this.workSettings.autoCompactTokens,
        tempRoots: this.tempRoots,
        refused: this.folderRules.refused.map((f) => realFolder(f)),
        checkCwd: (path) => checkWorkFolder(path, this.folderRules),
        permission: { modeOf: (id) => this.modeOf(id), watched: () => this.hostSinks.size > 0 },
        never: this.never,
        sessionDir: (id) => this.workSessionDir(id),
        pdfFacts: (sessionId, pdf) => this.pdfFacts(sessionId, pdf),
        readLocalLive,
        listener: this.listenerFor('work'),
      }),
      personal: new AgentHost({
        ...common,
        paths: ownPaths,
        mode: 'personal',
        chatSkills,
        personal: () => this.personal?.agent,
        personalServer: options.personalServer ?? {
          command: (options.webServer ?? { command: process.execPath }).command,
          script: personalServerScript(),
        },
        webServer: options.webServer ?? { command: process.execPath, script: webServerScript() },
        extraCaCerts: options.extraCaCerts,
        username: options.username,
        maxAnswerTokens: () => this.workSettings.maxAnswerTokens,
        autoCompactTokens: () => this.workSettings.autoCompactTokens,
        sessionDir: (id) => this.sessionDir('personal', id),
        listener: this.personalListener(),
      }),
    };
    const runs = new PersonalRuns(this.hosts.personal, () => this.needles());
    this.runHost = {
      run: (input) => {
        this.personalUses(input.modelId);
        return runs.run(input);
      },
    };
    this.threadHost = {
      create: (input) => this.threadCreate(input),
      prompt: (id, input, modelId, peer) => this.threadPrompt(id, input, modelId, peer),
      context: (id) => this.threadContext(id),
      busy: (id) => this.threadBusy(id),
      turn: (id) => this.hosts.personal.turnState(id),
      addresses: (id) => this.hosts.personal.ledger(id)?.members() ?? [],
      accounts: (id) => this.hosts.personal.sessionAccounts(id),
      hasRead: (id) => this.hosts.personal.hasRead(id),
      entries: (id) => this.threadEntries(id),
      close: (id) => this.threadClose(id),
      remove: (ids) => this.personalRemove(ids),
      stop: () => this.hosts.personal.restart(),
      wipe: () => this.personalWipe(),
    };
    options.notices?.follow({
      read: (id) => this.noticeFacts(id),
      draftWaits: (id, since) => this.draftWaits(id, since),
      imessageDraftWaits: (id, since) => this.imessageDraftWaits(id, since),
    });
    options.browser?.attach({
      session: (key) => {
        const found = this.hosts.chat.browserSession(key) ?? this.hosts.work.browserSession(key);
        return found === null
          ? null
          : { conv: found.conv, images: this.modelImages.get(found.modelId)?.images === true };
      },
      allowsOpen: (key, url) =>
        this.hosts.chat.browserAllowsOpen(key, url) || this.hosts.work.browserAllowsOpen(key, url),
      ledgerAdd: (key, add) => {
        this.hosts.chat.browserLedgerAdd(key, add);
        this.hosts.work.browserLedgerAdd(key, add);
      },
      holdCap: (key, owner, on) => this.hosts.chat.browserHoldCap(key, owner, on),
      stopped: (key, owner, reason) => {
        this.hosts.chat.browserStopped(key, owner, reason);
        this.hosts.work.browserStopped(key, owner, reason);
      },
      tabClosed: (conv) => {
        this.hosts.chat.browserTabClosed(conv);
        this.hosts.work.browserTabClosed(conv);
      },
      screenshot: (conv, toolCallId, image) => {
        const bytes = writeBrowserShot(this.opts.paths.browserShots, conv, toolCallId, image);
        if (bytes === null) return;
        let byCall = this.shotSizes.get(conv);
        if (byCall === undefined) {
          byCall = new Map();
          this.shotSizes.set(conv, byCall);
        }
        byCall.set(toolCallId, bytes);
      },
    });
  }

  /** Work: `childId` is an agent the conversation started: in the running process, or by its stored link. */
  private ownsChild(id: string, childId: string): boolean {
    return this.hosts.work.ownsChild(id, childId) || this.workReader.scan().parentOf.get(childId)?.parentId === id;
  }

  /** Where the Work agent stores a session, as its reader finds it; kept once found, since it never moves. */
  private workSessionDir(id: string): string | null {
    const kept = this.workDirs.get(id);
    if (kept !== undefined) return kept;
    const dir = this.workReader.scan().sessions.get(id)?.dir ?? null;
    if (dir !== null) this.workDirs.set(id, dir);
    return dir;
  }

  // ── routes ───────────────────────────────────────────────────────────────────────────────────────────────────────

  async state(): Promise<ChatHostState> {
    return this.computeState();
  }

  /**
   * The conversations with a turn running, the thread of Personal, wake turns, workflow runs, helpers, commands and
   * monitors included: quitting stops them. A background run of Personal is not one: it waits for the next start.
   * Synchronous: no worker, no fs.
   */
  busyConversations(): string[] {
    const out = new Set<string>();
    for (const mode of CHAT_MODES) {
      for (const a of this.hosts[mode].active()) if (a.busy || a.background || a.tasks > 0) out.add(a.sessionId);
    }
    return [...out];
  }

  /**
   * The models that work for the user in Chat and Work now: an answer, or a view of one (the UI pass). One that waits
   * for the user's answer needs no engine.
   */
  workingModels(): string[] {
    const rows = LISTED_MODES.flatMap((mode) => this.hosts[mode].active());
    const work = rows.filter((row) => (row.busy && !row.waiting) || row.background || row.op !== null);
    const ids = work.map((row) => row.sessionId);
    const { workingOn } = this.uiPasses;
    if (workingOn !== null) ids.push(workingOn);
    return ids.map((id) => this.conversations.get(id)?.info.modelId ?? '');
  }

  /** The model builds a view of an answer now (the UI pass). No list of turns shows it. */
  buildsView(): boolean {
    return this.uiPasses.workingOn !== null;
  }

  /** {@link busyConversations} less the turns already stopping for another cause (a Stop, a cap): a close keeps it. */
  closingConversations(): string[] {
    const out = new Set<string>();
    for (const mode of CHAT_MODES) {
      for (const a of this.hosts[mode].active()) if ((a.busy && !a.stopping) || a.background) out.add(a.sessionId);
    }
    return [...out];
  }

  /**
   * Every redaction needle, once the Keychain and the endpoint answered or {@link NEEDLES_WAIT_MS} passed: a route
   * that sends session text must answer inside the RPC deadline, and a later read redacts what was not known yet.
   */
  async redactionNeedles(): Promise<string[]> {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const budget = new Promise<void>((resolve) => {
      timer = setTimeout(resolve, this.opts.needlesWaitMs ?? NEEDLES_WAIT_MS);
    });
    try {
      await Promise.race([this.loadNeedles(), budget]);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
    return needleList(this.needles());
  }

  /**
   * The app's keys and tokens for Export for debug, and whether every store answered in time: when one did not, or
   * failed, a key may be missing from the list and the sheet says so.
   */
  async exportNeedles(): Promise<{ needles: string[]; complete: boolean }> {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const budget = new Promise<'late'>((resolve) => {
      timer = setTimeout(() => resolve('late'), this.opts.needlesWaitMs ?? NEEDLES_WAIT_MS);
    });
    const read = Promise.all([
      this.opts.readEndpoint(),
      this.providers.settled().then(() => this.providers.refreshKeys()),
    ]).then(
      ([endpoint]) => {
        if (endpoint !== null) this.inferenceToken = endpoint.token;
        return 'read' as const;
      },
      () => 'failed' as const,
    );
    let how: 'read' | 'failed' | 'late';
    try {
      how = await Promise.race([read, budget]);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
    return { needles: needleList(this.needles()), complete: how === 'read' && this.providers.keysKnown() };
  }

  /** The engine and the chat models it holds now, with their windows: what Export for debug's model check uses. */
  async checkEngine(): Promise<{
    url: string;
    token: string;
    resident: string[];
    windows: Map<string, number | null>;
  } | null> {
    const endpoint = await this.endpoint();
    if (endpoint === null) return null;
    const state = await this.state();
    return {
      url: endpoint.url,
      token: endpoint.token,
      resident: state.resident.map((r) => r.modelId),
      windows: new Map(state.models.map((m) => [m.id, m.contextTokens])),
    };
  }

  /** A picture of a message conversation `id` sent in this app run, by its entry's `picturesRef` and its `block`. */
  livePicture(id: string, ref: string, block: number): LiveAnswer {
    return this.livePictures.get(id, ref, block);
  }

  /** `peer`: a paired peer sent it, so the session start and its first turn ask 1Password nothing. */
  async create(
    input: CreateConversationInput,
    peer = false,
    internal?: { isolatedExternal?: boolean },
  ): Promise<{ conversation: ConversationInfo; turnId: string }> {
    this.assertOpen();
    const mode = input.mode;
    // Before the session exists: a refused command or folder must not leave a conversation behind.
    if (checkCommand(mode, input.text, null) === 'refused') throw chatRouteError('slash-text');
    await assertSendPaths(mode, input.attachments ?? [], this.folderRules);
    const none = mode === 'work' && input.noFolder === true;
    let cwd: string | undefined;
    if (mode === 'work' && !none) {
      const folder = await checkWorkFolder(input.cwd ?? '', this.folderRules);
      if (!folder.ok) throw cwdError(folder.problem);
      cwd = folder.path;
      this.hold(cwd);
    } else if (mode === 'chat') {
      await this.assertChatReady();
    }
    const slow: { settled: Promise<void> | null } = { settled: null };
    try {
      const endpoint = await this.endpoint();
      if (endpoint === null) throw chatRouteError('inference-stopped');
      const modelId = input.modelId ?? (await this.state()).defaultModelId ?? undefined;
      if (modelId === undefined) throw chatRouteError('no-models');
      const family = await this.checkImages(mode, modelId, input.attachments);
      checkPictureRoom(null, input.attachments ?? [], family, this.opts.maxPicturesBase64 ?? CHAT_PICTURES_MAX_BASE64);
      for (const item of input.attachments ?? []) {
        if (isToolPdf(item) && !this.pdfStore.complete(item.stage, item.pages)) {
          throw chatRouteError('attachment-refused');
        }
      }
      if (none) {
        cwd = await this.newScratch();
        this.hold(cwd);
      }
      this.keepUploads(input.attachments ?? []);
      this.creates += 1;
      try {
        return await this.createIn(
          mode,
          input,
          modelId,
          cwd,
          (settled) => {
            slow.settled = settled;
          },
          peer,
          internal?.isolatedExternal === true,
        );
      } finally {
        this.creates -= 1;
        if (this.creates === 0) this.early.clear();
      }
    } finally {
      if (cwd !== undefined) {
        const folder = cwd;
        // A session that answers past the budget may still start in the folder: it is kept until that settles.
        if (slow.settled === null) await this.leaveFolder(folder, none);
        else void slow.settled.then(() => this.leaveFolder(folder, none)).catch(() => {});
      }
    }
  }

  /**
   * A new empty folder under the scratch root, recorded before the agent gets it and checked by the folder rule; it
   * is removed when the record cannot be written or the rule refuses it.
   */
  private async newScratch(): Promise<string> {
    const made = await makeScratch(this.scratch, this.now());
    if (made === null) throw folderNotMadeError();
    try {
      await this.scratchFolders.add(made);
    } catch {
      await removeIfEmpty(made);
      throw folderNotMadeError();
    }
    const folder = await checkWorkFolder(made, this.folderRules);
    if (!folder.ok) {
      await this.removeScratch(made);
      throw cwdError(folder.problem);
    }
    return folder.path;
  }

  private hold(cwd: string): void {
    this.opening.set(cwd, (this.opening.get(cwd) ?? 0) + 1);
  }

  private release(cwd: string): void {
    const left = (this.opening.get(cwd) ?? 0) - 1;
    if (left > 0) this.opening.set(cwd, left);
    else this.opening.delete(cwd);
  }

  /**
   * The end of a create's hold on its folder. A folder made for it that no conversation has is removed when empty:
   * once the conversation is stored it is its folder for life.
   */
  private async leaveFolder(cwd: string, made: boolean): Promise<void> {
    this.release(cwd);
    if (made && !this.cwdInUse(cwd)) await this.removeScratch(cwd);
  }

  /** Removes a folder the app made when it is empty, and its record with it. */
  private async removeScratch(cwd: string): Promise<void> {
    if (await removeIfEmpty(cwd)) await this.scratchFolders.drop(cwd);
  }

  /** A conversation this service holds runs in `cwd`. */
  private holdsCwd(cwd: string, except?: string): boolean {
    for (const c of this.conversations.values()) {
      if (c.info.mode === 'work' && c.info.cwd === cwd && c.info.id !== except) return true;
    }
    return false;
  }

  /** A Work folder the app made for a conversation started without a folder, and still the folder it made. */
  private isScratchFolder(cwd: string): boolean {
    return this.scratchFolders.owns(cwd);
  }

  /** Where a none pick is read before its folder exists: a child of the scratch root that is not made. */
  private scratchStandIn(): string {
    return join(realFolder(this.scratch), stampName(this.now()));
  }

  /** The lines of a session the service does not hold yet, while a create is in flight: the newest are dropped. */
  private keepEarly(id: string, line: UpdateLine): void {
    const kept = this.early.get(id) ?? [];
    if (kept.length >= EARLY_LINES_MAX) return;
    kept.push(line);
    this.early.set(id, kept);
  }

  /** The new session, or `agent-slow` past the budget: `onSlow` then sees to the one that still comes. */
  private async inCreateBudget(created: Promise<CreatedSession>, onSlow: () => void): Promise<CreatedSession> {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const budget = new Promise<'slow'>((resolve) => {
      timer = setTimeout(() => resolve('slow'), this.opts.createBudgetMs ?? CREATE_BUDGET_MS);
    });
    try {
      const raced = await Promise.race([created, budget]);
      if (raced !== 'slow') return raced;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
    onSlow();
    throw chatRouteError('agent-slow');
  }

  /** `onSlow`: past the budget, the late session's end (its delete included) is handed there before `agent-slow`. */
  private async createIn(
    mode: ChatMode,
    input: CreateConversationInput,
    modelId: string,
    cwd: string | undefined,
    onSlow: (settled: Promise<void>) => void,
    peer: boolean,
    isolatedExternal = false,
  ): Promise<{ conversation: ConversationInfo; turnId: string }> {
    const host = this.hosts[mode];
    if (cwd !== undefined) this.assertNotSwitching(cwd);
    const created = host.createSession({
      modelId,
      ...(cwd === undefined ? {} : { cwd }),
      ...(peer ? { unlinkedOnly: true } : {}),
      ...(isolatedExternal ? { isolatedExternal: true } : {}),
    });
    const session = await this.inCreateBudget(created, () =>
      onSlow(
        created.then(
          (late) => host.deleteSession(late.sessionId, late.cwd).catch(() => {}),
          () => {},
        ),
      ),
    );
    const at = this.now();
    if (mode === 'work') {
      try {
        await this.indexWrite((index) => index.work.push({ id: session.sessionId, createdAt: at }), session.sessionId);
      } catch (error) {
        await host.deleteSession(session.sessionId, session.cwd).catch(() => {});
        throw error;
      }
      await this.never.ready();
    }
    const rules = mode === 'work' ? this.never.rulesOf(session.cwd).length : 0;
    const thinking = this.levelOn(input.thinking, session.modelId);
    if (thinking !== undefined) this.composerStore.setThinking(session.sessionId, thinking).catch(() => {});
    const conversation = this.newConversation({
      id: session.sessionId,
      mode,
      title: promptTitle(input.text),
      cwd: mode === 'work' ? session.cwd : null,
      modelId: session.modelId,
      createdAt: at,
      updatedAt: at,
      hot: true,
      permissionMode: 'ask',
      ...(rules > 0 ? { neverRules: rules } : {}),
      ...(thinking === undefined ? {} : { thinking }),
      ...(input.perfMetrics === true ? { perfMetrics: true } : {}),
    });
    conversation.marksLoaded = true;
    conversation.seed([], [], null);
    if (isolatedExternal) {
      this.isolatedExternalConversations.add(conversation.info.id);
      try {
        await this.persistIsolatedExternalConversations();
      } catch (error) {
        this.isolatedExternalConversations.delete(conversation.info.id);
        await host.deleteSession(session.sessionId, session.cwd).catch(() => {});
        throw error;
      }
    }
    this.conversations.set(conversation.info.id, conversation);
    // Lines the agent sent before the service held the conversation (a `session_start` hook's run), in order.
    for (const line of this.early.get(session.sessionId) ?? []) conversation.applyLine(line);
    this.early.delete(session.sessionId);
    const place = input.noFolder === true ? null : cwd;
    const grant =
      mode === 'work' && place !== undefined
        ? this.draft.claim(input.draft, place, session.sessionId, input.shownMode ?? 'ask')
        : null;
    if (input.draft !== undefined) this.scheduleState();
    if (grant !== null) await this.applyDraft(conversation, grant.mode, grant.by);
    if (input.perfMetrics === true) {
      // The first turn is dispatched by startTurn below: arm the host state and
      // the engine's per-session registry now, instead of waiting for a
      // follow-up PATCH after the conversation exists.
      host.setSessionPerfMetrics(session.sessionId, true);
      await host.syncPerfMetrics([session.sessionId], true).catch(() => {});
      await this.composerStore.setPerfMetrics(session.sessionId, true).catch(() => {});
    }
    let turnId: string;
    try {
      await this.placePdfs(conversation, input.attachments ?? []);
      turnId = this.startTurn(
        conversation,
        input.text,
        undefined,
        input.attachments,
        input.plan,
        undefined,
        peer ? 'peer' : 'local',
      ).turnId;
    } catch (error) {
      if (this.modeOf(session.sessionId) !== 'ask') this.lower(conversation, 'ask', 'user');
      throw error;
    }
    this.unstored.add(session.sessionId);
    this.scheduleState();
    this.emitHost({ type: 'conversations-changed' });
    return { conversation: conversation.publicInfo(), turnId };
  }

  /**
   * The mode picked on the New screen, or the default in Settings when the draft has no pick, for the conversation
   * just made from it: the same move up as the conversation's own route, before its first turn. Its confirm was the
   * pick's or the default's, so Auto names the temp folder the host computes. A failure leaves the conversation in
   * Ask; a mode line it wrote is closed.
   */
  private async applyDraft(
    conversation: Conversation,
    grant: 'auto' | 'bypass',
    by: 'user' | 'default',
  ): Promise<void> {
    const id = conversation.info.id;
    const epoch = this.epochOf(id);
    const temp = grant === 'auto' ? this.tempOf(conversation) : null;
    const run = (): Promise<{ mode: PermissionMode }> => this.raise(id, grant, epoch, temp, by);
    const next = this.permissionChain.then(run, run);
    this.permissionChain = next.catch(() => {});
    try {
      await next;
    } catch {
      const open = this.conversations.get(id) === conversation;
      if (open && this.modeOf(id) === 'ask' && (this.logged.get(id) ?? 'ask') !== 'ask') {
        this.lower(conversation, 'ask', 'user');
      }
    }
  }

  /**
   * The mode picked on the New Work screen, kept for `draft` and its folder until the first message makes the
   * conversation (`create` applies it there). The same laws as a conversation's mode: only a confirm's `up` moves up,
   * a move down is applied in this tick and calls back a move up that waits. Once the draft made its conversation, a
   * move down goes to that conversation and a move up is refused.
   */
  async setDraftPermissionMode(
    draft: string,
    target: PermissionMode,
    up: boolean,
    cwd: string | null,
    temp: string | null,
  ): Promise<{ mode: PermissionMode }> {
    this.assertOpen();
    const spent = this.draft.spent(draft);
    if (spent !== null) {
      if (up) throw modeChanged();
      this.permissionEpoch.set(spent, this.epochOf(spent) + 1);
      const conversation = this.conversations.get(spent);
      if (conversation !== undefined && MODE_RANK[target] < MODE_RANK[this.modeOf(spent)]) {
        this.lower(conversation, target, 'user');
      }
      return { mode: this.modeOf(spent) };
    }
    this.draft.epoch += 1;
    const epoch = this.draft.epoch;
    const mode = this.draft.modeOf(draft);
    if (MODE_RANK[target] < MODE_RANK[mode]) {
      this.draft.lower(draft, target);
      this.scheduleState();
      return { mode: target };
    }
    if (target === mode) return { mode };
    if (!up) throw modeChanged();
    let path: string | null = null;
    if (cwd !== null) {
      const folder = await checkWorkFolder(cwd, this.folderRules);
      if (!folder.ok) throw cwdError(folder.problem);
      path = folder.path;
    }
    this.assertOpen();
    if (this.draft.epoch !== epoch) throw modeChanged();
    if (target === 'auto') {
      const place = path ?? this.scratchStandIn();
      const covered = typedTop(tempRoots({ cwd: place, home: this.home, temp: this.tempRoots })[0]);
      if (covered !== null && temp !== covered) {
        throw new ApiError('E_CONFLICT', 'The Auto text did not name the temp folder.', 'temp-unnamed');
      }
    }
    this.draft.set(draft, target === 'auto' ? 'auto' : 'bypass', path);
    this.scheduleState();
    return { mode: target };
  }

  /** The New Work screen's draft is gone (the folder changed, the page left): only its own pick goes. */
  leaveDraft(draft: string): void {
    this.assertOpen();
    if (this.draft.leave(draft)) this.scheduleState();
  }

  getWorkSettings(): WorkSettings {
    return { ...this.workSettings };
  }

  /**
   * Saves the Work settings. A change of `claudeCode` marks the Work host stale: an idle agent stops at once, a
   * running answer keeps the agent it started with, and the next start reads the new value. A change of
   * `maxAnswerTokens` or `autoCompactTokens` does the same to every host, but it also waits for a paused run; the
   * other two settings never touch Chat.
   * `defaultPermissionMode` keeps the laws of a conversation's mode: a move down is in memory in this tick (the New
   * screen and the next create see it at once), calls back a raise that waits, and answers once it is on disk; a raise
   * needs `up` (the confirm's answer), is written before memory takes it, and is refused when another request named
   * the default meanwhile. Memory is the truth: a save takes into memory only the fields it changed that no newer
   * request named, and a raise refused after its write landed writes the live value back before its 409, so the file
   * equals memory once the saves are done. No open conversation changes.
   */
  async setWorkSettings(patch: WorkSettingsPatch): Promise<WorkSettings> {
    this.assertOpen();
    const target = patch.defaultPermissionMode;
    let raise: PermissionMode | null = null;
    if (target !== undefined) {
      this.defaultEpoch += 1;
      const from = this.workSettings.defaultPermissionMode;
      if (MODE_RANK[target] < MODE_RANK[from]) {
        this.workSettings = { ...this.workSettings, defaultPermissionMode: target };
        this.draft.epoch += 1;
        this.scheduleState();
      } else if (MODE_RANK[target] > MODE_RANK[from]) {
        if (patch.up !== true) throw modeChanged();
        // A default Auto start covers the temp root with no confirm of its own: this confirm must have named it.
        const covered = target === 'auto' ? typedTop(this.tempRoots[0]) : null;
        if (covered !== null && patch.temp !== covered) {
          throw new ApiError('E_CONFLICT', 'The Auto text did not name the temp folder.', 'temp-unnamed');
        }
        raise = target;
      }
    }
    if (patch.claudeCode !== undefined) this.claudeCodeEpoch += 1;
    if (patch.maxAnswerTokens !== undefined) this.maxAnswerTokensEpoch += 1;
    const defaultEpoch = this.defaultEpoch;
    const claudeCodeEpoch = this.claudeCodeEpoch;
    const maxAnswerTokensEpoch = this.maxAnswerTokensEpoch;
    const run = this.workSettingsChain.then(async () => {
      this.assertOpen();
      if (raise !== null && this.defaultEpoch !== defaultEpoch) throw modeChanged();
      const code = patch.claudeCode !== undefined && this.claudeCodeEpoch === claudeCodeEpoch ? patch.claudeCode : null;
      const answerTokens =
        patch.maxAnswerTokens !== undefined && this.maxAnswerTokensEpoch === maxAnswerTokensEpoch
          ? patch.maxAnswerTokens
          : null;
      // No epoch: a save names one model, so an older one still counts, and the saves run in order.
      const limit = patch.autoCompactTokens;
      const next: WorkSettings = { ...this.workSettings };
      if (code !== null) next.claudeCode = code;
      if (answerTokens !== null) next.maxAnswerTokens = answerTokens;
      if (limit !== undefined)
        next.autoCompactTokens = withAutoCompactLimit(next.autoCompactTokens, limit.base, limit.tokens);
      if (raise !== null) next.defaultPermissionMode = raise;
      await this.saveWorkSettings(next);
      // Only what this save changed, and only where no newer request named the field since.
      const live: WorkSettings = { ...this.workSettings };
      if (code !== null && this.claudeCodeEpoch === claudeCodeEpoch) live.claudeCode = code;
      if (answerTokens !== null && this.maxAnswerTokensEpoch === maxAnswerTokensEpoch)
        live.maxAnswerTokens = answerTokens;
      live.autoCompactTokens = next.autoCompactTokens;
      const raised = raise !== null && this.defaultEpoch === defaultEpoch ? raise : null;
      if (raised !== null) live.defaultPermissionMode = raised;
      const stale = live.claudeCode !== this.workSettings.claudeCode;
      const tokensStale =
        live.maxAnswerTokens !== this.workSettings.maxAnswerTokens ||
        !sameAutoCompactLimits(live.autoCompactTokens, this.workSettings.autoCompactTokens);
      const moved = live.defaultPermissionMode !== this.workSettings.defaultPermissionMode;
      this.workSettings = live;
      if (stale) this.hosts.work.markStale();
      if (tokensStale) for (const mode of CHAT_MODES) this.hosts[mode].markStaleSoon();
      if (moved) {
        this.draft.epoch += 1;
        this.scheduleState();
      }
      if (raise !== null && raised === null) {
        // Refused after its write landed: the file goes back to the live value before the 409.
        await this.saveWorkSettings({ ...this.workSettings });
        throw modeChanged();
      }
      return { ...this.workSettings };
    });
    this.workSettingsChain = run.catch(() => {});
    return run;
  }

  /** Writes `next` when it differs from the file. */
  private async saveWorkSettings(next: WorkSettings): Promise<void> {
    const saved = this.savedWorkSettings;
    if (
      next.claudeCode === saved.claudeCode &&
      next.defaultPermissionMode === saved.defaultPermissionMode &&
      next.maxAnswerTokens === saved.maxAnswerTokens &&
      sameAutoCompactLimits(next.autoCompactTokens, saved.autoCompactTokens)
    ) {
      return;
    }
    await this.writeSettingsFile(next);
    this.savedWorkSettings = { ...next };
  }

  private writeSettingsFile(next: WorkSettings): Promise<void> {
    return writeWorkSettings(this.opts.paths.workSettings, next);
  }

  /** Whether the user has tool hooks for a Work folder, or (null) for a folder of the scratch root; a read error says yes. */
  async workHooks(cwd: string | null): Promise<{ userHooks: boolean }> {
    let path = this.scratchStandIn();
    if (cwd !== null) {
      const folder = await checkWorkFolder(cwd, this.folderRules);
      if (!folder.ok) throw cwdError(folder.problem);
      path = folder.path;
    }
    const place: SettingsPlace = { home: this.home, agentHome: this.workHome, cwd: path };
    return { userHooks: await findUserHooks(place).catch(() => true) };
  }

  /** A folder a Work message would attach, checked when it is added: its real path and name, or why not. */
  async attachFolder(path: string): Promise<AttachFolderReply> {
    return checkAttachFolder(path, this.folderRules);
  }

  /** A file a Work message would name by its path, checked when it is added. */
  async attachFile(path: string): Promise<AttachFileReply> {
    return checkAttachFile(path, this.folderRules);
  }

  /** The message passed its checks: a file a phone sent for it is no longer the app's to delete. */
  private keepUploads(attachments: readonly AttachmentInput[]): void {
    this.uploads.keep(attachments.flatMap((item) => (item.kind === 'path' ? [item.path] : [])));
  }

  /** Work: a chunk of a file that a paired phone sends. The answer says what the host has, and the file at the end. */
  async upload(id: string, chunk: UploadChunk): Promise<UploadReply> {
    this.assertOpen();
    let reply: UploadReply | 'refused' | 'full';
    try {
      reply = await this.uploads.take(id, chunk);
    } catch {
      throw new ApiError('E_UNAVAILABLE', 'The computer could not save the file.', 'upload-save');
    }
    if (reply === 'refused') throw chatRouteError('attachment-refused');
    if (reply === 'full') {
      throw new ApiError('E_UNAVAILABLE', 'The computer has too little free space for the file.', 'upload-full');
    }
    return reply;
  }

  /** The chip of an upload was removed before Send. */
  async dropUpload(id: string): Promise<Record<string, never>> {
    await this.uploads.drop(id);
    return {};
  }

  /** The New screen's branch tray: the work tree of a Work folder, its branches and its uncommitted change count. */
  async workGit(cwd: string): Promise<WorkGit> {
    const folder = await checkWorkFolder(cwd, this.folderRules);
    if (!folder.ok) throw cwdError(folder.problem);
    const key = await repoKey(folder.path);
    return this.inGitChain(key, async () => {
      const env = await this.gitEnv();
      const bin = await this.gitBinary(env);
      if (bin === null) return { kind: 'no-git' };
      return this.gitView(await readRepo(bin, folder.path, env, this.gitDeps));
    });
  }

  /**
   * Switches the folder's work tree to a local branch the read lists, in the work tree's chain: the folder rule, then
   * no working Work conversation and no create in it, then the list and the change count again; a folder with
   * uncommitted changes, or whose count is unknown, never switches. Git's refusal is an outcome, not an error.
   */
  async switchWorkBranch(input: { cwd: string; branch: string }): Promise<WorkSwitchReply> {
    const folder = await checkWorkFolder(input.cwd, this.folderRules);
    if (!folder.ok) throw cwdError(folder.problem);
    const key = await repoKey(folder.path);
    return this.inGitChain(key, async () => {
      if (overlapCount(key, this.busyFolders()) > 0) throw workGitError('folder-busy');
      const env = await this.gitEnv();
      const bin = await this.gitBinary(env);
      if (bin === null) throw workGitError('git-unavailable');
      const read = await readRepo(bin, folder.path, env, this.gitDeps);
      if (read.kind !== 'repo') throw workGitError('git-unavailable');
      if (overlapCount(read.top, this.busyFolders()) > 0) throw workGitError('folder-busy');
      if (!read.refs.some((ref) => ref.name === input.branch)) throw workGitError('branch-unknown');
      if ('branch' in read.head && read.head.branch === input.branch) {
        return { outcome: 'switched', git: this.gitView(read) };
      }
      if (read.changes === null) throw workGitError('status-unknown');
      if (read.changes > 0) throw workGitError('dirty');
      this.switching.push(read.top);
      let run: SwitchRun;
      try {
        run = await switchBranch(bin, read.top, input.branch, env, this.gitDeps);
      } finally {
        this.switching.splice(this.switching.indexOf(read.top), 1);
      }
      const after = this.gitView(await readRepo(bin, folder.path, env, this.gitDeps));
      return { ...run, git: after };
    });
  }

  private async gitEnv(): Promise<Record<string, string>> {
    const loginPath = (await this.opts.workLoginPath) ?? null;
    return gitEnv(this.opts.baseEnv ?? process.env, this.home, loginPath, this.gitDeps.platform);
  }

  private async gitBinary(env: Readonly<Record<string, string>>): Promise<string | null> {
    if (this.gitBin !== null) return this.gitBin;
    const finding = (this.gitFinding ??= resolveGit(env, this.gitDeps).finally(() => {
      if (this.gitFinding === finding) this.gitFinding = null;
    }));
    const found = await finding;
    if (found !== null) this.gitBin = found;
    return found;
  }

  /**
   * The folders a branch switch must leave alone: each working Work conversation's, and each a create or a fork holds
   * (the agent opens it before its session counts as working).
   */
  private busyFolders(): string[] {
    return [...this.hosts.work.workingFolders(), ...this.opening.keys()];
  }

  /** Work: refused while `git switch` runs in a work tree that holds `cwd` or lies in it. */
  private assertNotSwitching(cwd: string): void {
    if (overlapCount(cwd, this.switching) > 0) throw workGitError('folder-busy');
  }

  private inGitChain<T>(folder: string, run: () => Promise<T>): Promise<T> {
    const key = folderKey(folder);
    const next = (this.gitChains.get(key) ?? Promise.resolve()).then(run, run);
    const tail = next.then(
      () => undefined,
      () => undefined,
    );
    this.gitChains.set(key, tail);
    void tail.then(() => {
      if (this.gitChains.get(key) === tail) this.gitChains.delete(key);
    });
    return next;
  }

  private gitView(read: GitRead): WorkGit {
    if (read.kind !== 'repo') return { kind: read.kind };
    const current = 'branch' in read.head ? read.head.branch : null;
    const ordered = orderBranches(read.refs, current);
    return {
      kind: 'repo',
      top: read.top,
      head: read.head,
      branches: ordered.slice(0, BRANCHES_SHOWN).map((ref) => ({
        name: ref.name,
        at: ref.at,
        current: ref.name === current,
        elsewhere: ref.elsewhere,
      })),
      total: read.refs.length,
      busy: overlapCount(read.top, this.hosts.work.workingFolders()),
      changes: read.changes,
    };
  }

  private assertNotIsolatedExternal(id: string): void {
    if (this.isolatedExternalConversations.has(id)) {
      throw new ApiError(
        'E_CONFLICT',
        'This conversation is reserved for external iMessage replies and cannot accept local messages.',
        'imessage-isolated',
      );
    }
  }

  private persistIsolatedExternalConversations(): Promise<void> {
    const run = async (): Promise<void> => {
      const path = this.opts.paths.imessageIsolated;
      const dir = dirname(path);
      await mkdir(dir, { recursive: true, mode: 0o700 });
      await chmod(dir, 0o700);
      const payload = `${JSON.stringify({ v: 1, ids: [...this.isolatedExternalConversations].sort() })}\n`;
      await writeFileAtomic(path, payload, 0o600);
    };
    const next = this.isolatedExternalWrite.then(run, run);
    this.isolatedExternalWrite = next.catch(() => {});
    return next;
  }

  /**
   * `plan` (Work only): the message asks for plan mode (`true`) or leaves it (`false`). `whenBusy: 'queue'`: while
   * an answer, a wake, a history op or a recap runs the message joins the queue (`{queued}`) instead of the busy
   * refusal; an idle conversation starts the turn as without it, and a held queue stays held under it. One queued
   * while a history op or a recap runs goes when that ends, as it would have gone at once, though older rows are held
   * (`QueueRow.unheld`). `whenBusy:
   * 'now'` (Work, text only, ⌘Enter): while an answer runs the text goes to it as a Send now (`{steered}`); a refused
   * or late one joins the queue and says so (`steer`).
   */
  async prompt(
    id: string,
    text: string,
    attachments?: readonly AttachmentInput[],
    plan?: boolean,
    whenBusy?: undefined,
    unlinkedOnly?: boolean,
    uiEvent?: UiEvent,
    internal?: { allowIsolatedExternal?: boolean },
  ): Promise<{ turnId: string }>;
  async prompt(
    id: string,
    text: string,
    attachments: readonly AttachmentInput[] | undefined,
    plan: boolean | undefined,
    whenBusy: 'queue' | 'now',
    unlinkedOnly?: boolean,
    uiEvent?: UiEvent,
    internal?: { allowIsolatedExternal?: boolean },
  ): Promise<PromptReply>;
  /**
   * `unlinkedOnly`: a paired peer sent it, so its turn (queued or not) asks 1Password nothing. `uiEvent`: a view's
   * Button, Option or Fix sent it: the sent mark goes to the pages, and the hidden note goes with its turn (queued or
   * not). A stale event marks nothing; the text still goes.
   */
  async prompt(
    id: string,
    text: string,
    attachments: readonly AttachmentInput[] = [],
    plan?: boolean,
    whenBusy?: 'queue' | 'now',
    unlinkedOnly = false,
    uiEvent?: UiEvent,
    internal?: { allowIsolatedExternal?: boolean },
  ): Promise<PromptReply> {
    this.assertOpen();
    const conversation = await this.known(id);
    if (internal?.allowIsolatedExternal !== true) this.assertNotIsolatedExternal(id);
    const mode = conversation.info.mode;
    if (plan !== undefined && mode !== 'work') throw ApiError.badRequest(PLAN_WORK_ONLY);
    if (whenBusy === 'now' && mode !== 'work') throw ApiError.conflict(STEER_WORK_ONLY, 'steer-work-only');
    const host = this.hosts[mode];
    await this.checkSlash(conversation, text);
    const cwd = await this.sendChecks(conversation, attachments, whenBusy === undefined);
    const uiHeld = uiEvent === undefined ? null : await this.uiHold(conversation);
    // The sent mark goes once the message goes (a refused message marks nothing); a view's message never steers.
    const viewNote = (): MessageExtras => {
      if (uiHeld === null || uiEvent === undefined) return {};
      const { ops, note } = uiHeld.feed.sent(uiEvent);
      conversation.uiOps(ops);
      return note === null ? {} : { uiNote: note, uiEntry: uiEvent.entry };
    };
    try {
      // A typed message waits for a recap being written; without `whenBusy` it starts, and the agent drops the recap.
      if (whenBusy !== undefined && host.recapState(id) !== null) {
        return this.enqueue(conversation, text, attachments, plan, unlinkedOnly, viewNote);
      }
      if (host.isBusy(id) || this.rewinding.has(id) || (whenBusy === 'queue' && host.goalRuns(id))) {
        if (whenBusy === undefined) throw chatRouteError('conversation-busy');
        if (whenBusy === 'queue' || attachments.length > 0 || isSlashText(text) || uiEvent !== undefined) {
          return this.enqueue(conversation, text, attachments, plan, unlinkedOnly, viewNote);
        }
        const steered = await this.steerText(conversation, text, plan, unlinkedOnly);
        if (steered !== null) return steered;
      }
      const extras = viewNote();
      try {
        const by = unlinkedOnly ? 'peer' : 'local';
        return {
          turnId: this.startTurn(conversation, text, cwd, attachments, plan, undefined, by, extras).turnId,
        };
      } catch (error) {
        if (whenBusy !== undefined && (host.isBusy(id) || this.rewinding.has(id))) {
          return this.enqueue(conversation, text, attachments, plan, unlinkedOnly, () => extras);
        }
        throw error;
      }
    } finally {
      uiHeld?.release();
    }
  }

  /** Whether views draw: the generated UI engine loaded (the first call loads it). */
  async uiAvailable(): Promise<boolean> {
    return (await this.genui()) !== null;
  }

  /** `POST …/ui/input`: a bound control of a settled fence moved. Its ops go to the pages as one ui-only event. */
  async uiInput(id: string, input: UiInput): Promise<Record<string, never>> {
    this.assertOpen();
    const conversation = await this.known(id);
    this.assertNotIsolatedExternal(id);
    if (!conversation.hasBase()) await this.loadBase(conversation);
    const held = await this.uiHold(conversation);
    if (held === null) throw uiError('ui-stale');
    try {
      const out = held.feed.input(input);
      if ('refused' in out) throw uiError(out.refused);
      conversation.uiOps(out.ops);
      return {};
    } finally {
      held.release();
    }
  }

  /**
   * `POST …/ui/pass`: Try again on a marker whose pass failed or never ran; one that drew already is stale (a page
   * that missed it). Queued: it runs when no pass runs and the conversation runs no turn.
   */
  async uiPass(id: string, ref: UiFenceRef): Promise<Record<string, never>> {
    this.assertOpen();
    const conversation = await this.known(id);
    this.assertNotIsolatedExternal(id);
    if (!conversation.hasBase()) await this.loadBase(conversation);
    if (this.uiPasses.isRunning(id, ref.key)) throw uiError('ui-busy');
    const held = await this.uiHold(conversation);
    if (held === null) throw uiError('ui-stale');
    try {
      if (held.feed.ask(ref) === null || held.feed.meta(ref)?.status === 'settled') throw uiError('ui-stale');
      if (this.uiPasses.isRunning(id, ref.key)) throw uiError('ui-busy');
      this.uiPasses.enqueue(id, ref);
      return {};
    } finally {
      held.release();
    }
  }

  /**
   * The allow rule for slash text (`commands.ts`), refused as `slash-text` before the message is sent or queued. A
   * name only a listed skill or workflow allows waits for the list the pull after a load brings; with no list (a
   * cold conversation) the host checks it once the session is loaded.
   */
  private async checkSlash(conversation: Conversation, text: string): Promise<void> {
    const mode = conversation.info.mode;
    if (checkCommand(mode, text, null) === 'plain') return;
    const rows = await this.hosts[mode].agentCommands(conversation.info.id);
    if (checkCommand(mode, text, rows) === 'refused') throw chatRouteError('slash-text');
  }

  /**
   * What a message must pass before its turn starts, sent by the user or by the queue: its folders, pictures, the Work
   * folder or the Chat skill, the stored transcript, the picture room, a fresh read of the engine, last no branch
   * switch in the Work folder. `busyFails`: a busy conversation is refused before the transcript is read. `model`: the
   * message goes to this one, not to the conversation's. A message of Personal stays when its session has notes that
   * may not go to the engine of now. Returns the Work folder.
   */
  private async sendChecks(
    conversation: Conversation,
    attachments: readonly AttachmentInput[],
    busyFails: boolean,
    model: string | null = null,
  ): Promise<string | undefined> {
    const mode = conversation.info.mode;
    await assertSendPaths(mode, attachments, this.folderRules);
    const hasMedia = attachments.some((a) => a.kind === 'image' || a.kind === 'pdf');
    const modelNow = (): string => model ?? conversation.info.modelId;
    let checkedModelId = modelNow();
    let family = await this.checkImages(mode, checkedModelId, attachments);
    let cwd: string | undefined;
    if (mode === 'work') {
      const problem = await this.folderState(conversation);
      if (problem !== null) throw cwdError(problem);
      cwd = conversation.info.cwd ?? undefined;
    } else if (mode === 'chat') {
      await this.assertChatReady();
    }
    const host = this.hosts[mode];
    if (busyFails && (host.isBusy(conversation.info.id) || this.rewinding.has(conversation.info.id))) {
      throw chatRouteError('conversation-busy');
    }
    if (!conversation.hasBase()) await this.loadBase(conversation);
    const maxBase64 = this.opts.maxPicturesBase64 ?? CHAT_PICTURES_MAX_BASE64;
    checkPictureRoom(conversation, attachments, family, maxBase64);
    if (busyFails && (host.isBusy(conversation.info.id) || this.rewinding.has(conversation.info.id))) {
      throw chatRouteError('conversation-busy');
    }
    await this.endpoint();
    if (cwd !== undefined) this.assertNotSwitching(cwd);
    const recheckModel = async (): Promise<void> => {
      while (hasMedia && modelNow() !== checkedModelId) {
        checkedModelId = modelNow();
        family = await this.checkImages(mode, checkedModelId, attachments);
        checkPictureRoom(conversation, attachments, family, maxBase64);
      }
    };
    await recheckModel();
    await this.placePdfs(conversation, attachments);
    await recheckModel();
    const stays = mode === 'personal' ? this.personal?.agent.refuseSend(conversation.info.id) : null;
    if (stays != null) throw ApiError.conflict(stays, 'notes-stay');
    this.keepUploads(attachments);
    return cwd;
  }

  /**
   * Moves the stage of each PDF for the tool to the conversation's page folders; a stage already moved for it stays
   * there. A stage that is not complete, or is another conversation's, is `attachment-refused`.
   */
  private async placePdfs(conversation: Conversation, attachments: readonly AttachmentInput[]): Promise<void> {
    for (const item of attachments) {
      if (!isToolPdf(item)) continue;
      const id = await this.pdfStore.place(
        item.stage,
        item.pages,
        this.opts.paths.workPdf,
        conversation.info.id,
        item.name,
      );
      if (id === null) throw chatRouteError('attachment-refused');
    }
  }

  /**
   * A picture or a PDF goes to either mode (one for the PDF tool to Work while the tool is there), and only when the
   * model row takes images (`images`, as the host state lists it). Returns the checked model row's `family` (null when
   * no image or PDF is attached). The page blocks it first; this settles a model change that landed before this check.
   * A change still in flight is caught by the engine's 400 and the agent's retry without the images.
   */
  private async checkImages(
    mode: ChatMode,
    modelId: string,
    attachments: readonly AttachmentInput[] = [],
  ): Promise<string | null> {
    if (!attachments.some((a) => a.kind === 'image' || a.kind === 'pdf')) return null;
    if (attachments.some(isToolPdf) && (mode !== 'work' || !(await this.pdfToolWork()))) {
      throw chatRouteError('attachment-refused');
    }
    const row = (await this.state()).models.find((m) => m.id === modelId);
    if (row?.images !== true) throw chatRouteError('attachment-refused');
    return row.family;
  }

  /**
   * Work: a press on the goal strip. Pause while an answer, a wake or a history op runs is Stop (the agent pauses the
   * goal itself); else each is the agent's own `/goal pause|resume|clear`, sent through the checks of a typed message
   * (the page never sends that text). Resume and Clear while the conversation is busy: 409 `conversation-busy`.
   */
  async goal(id: string, action: GoalAction, unlinkedOnly = false): Promise<{ turnId: string } | { stopped: true }> {
    this.assertOpen();
    const conversation = await this.known(id);
    if (conversation.info.mode !== 'work') throw ApiError.badRequest(GOAL_WORK_ONLY);
    if (action === 'pause' && this.hosts.work.isBusy(id)) {
      await this.cancel(id);
      return { stopped: true };
    }
    return this.prompt(id, `/goal ${action}`, undefined, undefined, undefined, unlinkedOnly);
  }

  /**
   * A page of a PDF for the PDF tool, sent as the page draws it. `{stage}`: the stage that holds it. A page out of
   * order or of another count is `attachment-refused`.
   */
  async stagePdf(input: PdfStageInput): Promise<{ stage: string }> {
    this.assertOpen();
    let stage: string | null;
    try {
      stage = await this.pdfStore.stagePage(input.stage, input.page, input.pages, input.data);
    } catch {
      throw new ApiError('E_UNAVAILABLE', 'The page could not be saved.', 'pdf-save');
    }
    if (stage === null) throw chatRouteError('attachment-refused');
    return { stage };
  }

  /** A PDF's chip was removed before Send: its stage goes. */
  async dropPdfStage(stage: string): Promise<Record<string, never>> {
    await this.pdfStore.drop(stage);
    return {};
  }

  /**
   * Work: Read it now. The agent starts `read-pdf` on the PDF `pdf` of a message of this conversation by its own
   * `/workflow` command, with the message's text as the question: no model call, no permission request. 404 for a PDF
   * no message of the conversation sent to the tool; `conversation-busy` while it works or a run of the tool is not
   * over. Once the turn that sent the PDF ended, while the host decides its own start and while the turn of that start
   * runs, the answer is that turn.
   */
  async readPdf(id: string, pdf: string, unlinkedOnly = false): Promise<{ turnId: string }> {
    this.assertOpen();
    const mark = this.hostStarts.get(id);
    if (mark?.pdf === pdf && this.hosts.work.turnState(id)?.turnId !== mark.turnId) {
      const started = await mark.started;
      if (started !== null && this.hosts.work.turnState(id)?.turnId === started.turnId) return started;
    }
    return this.startPdfRead(id, pdf, 'you', unlinkedOnly ? 'peer' : 'local');
  }

  private async startPdfRead(id: string, pdf: string, by: PdfStartBy, turnBy: TurnBy): Promise<{ turnId: string }> {
    const conversation = await this.known(id);
    if (conversation.info.mode !== 'work') throw ApiError.badRequest(PDF_READ_WORK_ONLY);
    if (!conversation.hasBase()) await this.loadBase(conversation);
    const sent = conversation.toolPdf(pdf);
    const facts = sent === null ? null : await this.pdfFacts(id, pdf);
    if (sent === null || facts === null || facts.session !== id) throw ApiError.notFound(PDF_GONE);
    if (!facts.images || !facts.tool) throw chatRouteError('attachment-refused');
    const text = readPdfCommand(pdf, sent.text, sent.name, by);
    await this.checkSlash(conversation, text);
    const cwd = await this.sendChecks(conversation, [], true);
    // Checked in the tick that starts the turn: a run that started, or a move down to Ask, during the awaits counts.
    if (this.hosts.work.runs(id).some((r) => r.name === READ_PDF_WORKFLOW && (r.live || r.waiting))) {
      throw chatRouteError('conversation-busy');
    }
    if (by === 'app' && this.modeOf(id) === 'ask') throw chatRouteError('conversation-busy');
    // The host selects the model before the prompt goes: a move down to Ask during that wait counts too.
    const sendable = by === 'app' ? () => this.modeOf(id) !== 'ask' : undefined;
    return { turnId: this.startTurn(conversation, text, cwd, [], undefined, sendable, turnBy).turnId };
  }

  /** {@link hostStartPdf} once the turn `turn` that sent `pdf` ends, kept in {@link hostStarts} from its start. */
  private hostStart(
    conversation: Conversation,
    turn: { turnId: string; done: Promise<TurnResult> },
    pdf: string,
  ): void {
    const id = conversation.info.id;
    const started = turn.done.then((end) => this.hostStartPdf(conversation, end.outcome, pdf)).catch(() => null);
    const mark = { pdf, turnId: turn.turnId, started };
    this.hostStarts.set(id, mark);
    void started.then((made) => {
      if (made === null && this.hostStarts.get(id) === mark) this.hostStarts.delete(id);
    });
  }

  /**
   * Work in Auto or Bypass, a model of {@link HOST_START_FAMILIES}: the turn that sent the PDF `pdf` to the tool ended
   * and no `read-pdf` call of the model named it, whatever its answer, so the host starts it as Read it now does, in a
   * fork too (the PDF was sent there). Not in Ask, not after a Stop, a deny or a failed turn, and not while another turn
   * or a run of the tool goes on (Read it now stays offered). It follows the session's lead as it is when it starts.
   */
  private async hostStartPdf(
    conversation: Conversation,
    outcome: TurnOutcome | undefined,
    pdf: string,
  ): Promise<{ turnId: string } | null> {
    if (outcome === undefined || !HOST_START_OUTCOMES.has(outcome)) return null;
    const id = conversation.info.id;
    if (this.conversations.get(id) !== conversation) return null;
    if (this.modeOf(id) === 'ask') return null;
    const family = (await this.state()).models.find((m) => m.id === conversation.info.modelId)?.family;
    if (family === null || family === undefined || !HOST_START_FAMILIES.has(family)) return null;
    if (conversation.pdfCalled(pdf) !== false) return null;
    return this.startPdfRead(id, pdf, 'app', 'follow');
  }

  /** Work: the PDF tool is there, by the last agent start, else by the files in the agent home. */
  private pdfToolWork(): Promise<boolean> {
    const started = this.hosts.work.pdfTool();
    if (started !== null) return Promise.resolve(started);
    this.pdfToolChecked ??= pdfToolBlocked(this.workHome).then(
      (blocked) => !blocked,
      () => false,
    );
    return this.pdfToolChecked;
  }

  /**
   * Work: the page folder `pdf` names, whether the model of conversation `sessionId` sees images, and whether the
   * agent finds the app's PDF tool by its names there.
   */
  private async pdfFacts(sessionId: string, pdf: string): Promise<PdfFacts | null> {
    const meta = await readPdfMeta(this.opts.paths.workPdf, pdf);
    const conversation = this.conversations.get(sessionId);
    if (meta === null || conversation === undefined) return null;
    const modelId = conversation.info.modelId;
    const images = (await this.state()).models.find((m) => m.id === modelId)?.images === true;
    const cwd = conversation.info.cwd;
    const tool =
      cwd !== null &&
      (await this.pdfToolWork()) &&
      !(await pdfToolShadowed(cwd, this.workHome, this.home).catch(() => true));
    return { id: pdf, session: meta.session, name: meta.name, pages: meta.pages, images, tool };
  }

  /** The user's Stop: the queue is held, so nothing runs on by itself after it. */
  async cancel(id: string): Promise<{ cancelled: boolean }> {
    const conversation = await this.streamed(id);
    const cancelled = this.hosts[conversation.info.mode].cancel(id);
    if (cancelled) this.holdQueue(conversation, { why: 'stopped' });
    return { cancelled };
  }

  /**
   * Work: a queued row's Send now. The row leaves the list once the agent took it, and its text shows in the running
   * answer. A row with files (`steer-files`), a command (`steer-slash`) or a view's action and its note (`steer-view`)
   * runs as its own turn. 409 while no prompt is open, the row stays queued: `steer-not-now` when no answer runs (the
   * list sends the row by itself), `steer-busy` when the answer runs at a step that takes no message (its start, the
   * gap of an automatic continue, a history op, the agent's refusal), `steer-late` while an earlier Send now of the row
   * waits for its reply. 503 `steer-late` when the agent did not answer in time: the row stays, the list sends no row
   * meanwhile, and a late yes still moves it into the answer. A paired peer's press (`unlinkedOnly`), or a row that is
   * the peer's, sends the peer's words into the answer (`AgentHost.steer`).
   */
  async queueSend(id: string, rowId: string, unlinkedOnly = false): Promise<{ steered: true }> {
    const conversation = await this.streamed(id);
    this.assertNotIsolatedExternal(id);
    if (conversation.info.mode !== 'work') throw ApiError.conflict(STEER_WORK_ONLY, 'steer-work-only');
    const queue = this.queues.get(id);
    const row = queue?.row(rowId);
    if (queue === undefined || row === undefined) throw ApiError.notFound(QUEUE_ROW_GONE);
    if (row.attachments.length > 0)
      throw ApiError.conflict('A message with files runs as its own turn.', 'steer-files');
    if (isSlashText(row.text)) throw ApiError.conflict('A command runs as its own turn.', 'steer-slash');
    if (row.uiNote !== undefined) throw ApiError.conflict('A view action runs as its own turn.', 'steer-view');
    if (queue.isSteering(rowId)) throw ApiError.conflict(STEER_LATE, 'steer-late');
    const text = row.text;
    queue.setSteering(rowId, true);
    const outcome = await this.hosts.work.steer(id, text, unlinkedOnly || row.unlinkedOnly === true);
    if (outcome === 'sent') {
      this.steered(conversation, queue, rowId, text);
      return { steered: true };
    }
    if (outcome === 'not-now') {
      queue.setSteering(rowId, false);
      const answering = this.hosts.work.isBusy(id);
      void this.drainQueue(id, false);
      if (answering) throw ApiError.conflict(STEER_BUSY, 'steer-busy');
      throw ApiError.conflict(STEER_NOT_NOW, 'steer-not-now');
    }
    this.lateSteer(conversation, queue, rowId, text, outcome.late);
    throw new ApiError('E_UNAVAILABLE', STEER_LATE, 'steer-late');
  }

  /**
   * A row's new text (its edit ends), or a page opening or closing it for edit. 404 for a row that is gone. New text
   * from a paired peer (`peer`) makes the row the peer's, and a peer's change that lets the rows go
   * ({@link peerFreed}) makes them all the peer's.
   */
  async queueEdit(id: string, rowId: string, input: QueuePatchInput, peer = false): Promise<Record<string, never>> {
    const conversation = await this.streamed(id);
    this.assertNotIsolatedExternal(id);
    const queue = this.queues.get(id);
    const row = queue?.row(rowId);
    if (queue === undefined || row === undefined) throw ApiError.notFound(QUEUE_ROW_GONE);
    const waited = queue.waiting;
    if ('text' in input) {
      checkAttachments(row.attachments, input.text);
      queue.edit(rowId, input.text, peer);
    } else {
      queue.setEditing(rowId, input.editing, peer);
    }
    if (peer) this.peerFreed(queue, waited);
    this.queueChanged(conversation, queue);
    return {};
  }

  /** As for {@link queueEdit}: a paired peer's remove that lets the rows go makes them the peer's. */
  async queueRemove(id: string, rowId: string, peer = false): Promise<Record<string, never>> {
    const conversation = await this.streamed(id);
    const queue = this.queues.get(id);
    const row = queue?.row(rowId);
    const waited = queue?.waiting === true;
    if (queue === undefined || row === undefined || !queue.remove(rowId)) throw ApiError.notFound(QUEUE_ROW_GONE);
    this.abortedQueuedRows.delete(rowId);
    this.remoteQueuedRows.delete(rowId);
    this.notifyQueuedRow(rowId, { cancelled: true });
    if (peer) this.peerFreed(queue, waited);
    this.queueChanged(conversation, queue);
    await this.dropQueuedPdfs(conversation, queue, [row]);
    return {};
  }

  async queueClear(id: string): Promise<Record<string, never>> {
    const conversation = await this.streamed(id);
    const queue = this.queues.get(id);
    if (queue === undefined || (queue.size === 0 && queue.held === null)) return {};
    const before = queue.stored();
    queue.clear();
    this.queueChanged(conversation, queue);
    const left = new Set(queue.stored().map((r) => r.id));
    const gone = before.filter((r) => !left.has(r.id));
    for (const row of gone) {
      this.abortedQueuedRows.delete(row.id);
      this.remoteQueuedRows.delete(row.id);
      this.notifyQueuedRow(row.id, { cancelled: true });
    }
    await this.dropQueuedPdfs(conversation, queue, gone);
    return {};
  }

  /**
   * The page folders of the PDFs for the tool that the removed rows `rows` carried: placed at their Send, they go with
   * the row unless a row still queued or a message of the conversation names them.
   */
  private async dropQueuedPdfs(conv: Conversation, queue: ConversationQueue, rows: readonly QueueRow[]): Promise<void> {
    const toolPdfs = (of: readonly QueueRow[]) =>
      new Set(of.flatMap((r) => r.attachments.filter(isToolPdf).map((a) => pdfToolId(a.stage, a.pages))));
    const ids = toolPdfs(rows);
    if (ids.size === 0) return;
    if (!conv.hasBase()) await this.loadBase(conv).catch(() => {});
    if (!conv.hasBase()) return;
    const kept = toolPdfs(queue.stored());
    for (const pdf of ids) {
      if (kept.has(pdf) || conv.toolPdf(pdf) !== null) continue;
      await removePdf(this.opts.paths.workPdf, pdf, conv.info.id).catch(() => {});
    }
  }

  /**
   * Send next: the hold ends and the first row goes now when the conversation is free, else when it is. The press is
   * the user's yes, so the engine-lost wall and a due wake do not keep that row back. A paired peer's press
   * (`unlinkedOnly`) makes every row queued now the peer's, however late each one goes.
   */
  async queueRelease(id: string, unlinkedOnly = false): Promise<Record<string, never>> {
    const conversation = await this.streamed(id);
    this.assertNotIsolatedExternal(id);
    const queue = this.queues.get(id);
    if (queue === undefined) return {};
    const released = queue.release();
    const marked = unlinkedOnly && queue.peerReleased();
    if (released || marked) this.publishQueue(conversation, queue, marked);
    void this.drainQueue(id, true);
    return {};
  }

  /**
   * Compact now. Answers once the run started (a cold conversation loads inside it, and a local model can take
   * minutes); its state and its end ride the conversation's `compaction` events. Refused while a turn, a wake, a
   * workflow run, another history op or a recap is live, and while the engine is stopped.
   */
  async compact(id: string, unlinkedOnly = false): Promise<Record<string, never>> {
    this.assertOpen();
    const conversation = await this.known(id);
    this.assertNotIsolatedExternal(id);
    const mode = conversation.info.mode;
    let cwd: string | undefined;
    if (mode === 'work') {
      const problem = await this.folderState(conversation);
      if (problem !== null) throw cwdError(problem);
      cwd = conversation.info.cwd ?? undefined;
    } else {
      await this.assertChatReady();
    }
    const host = this.hosts[mode];
    await host.settled();
    this.opWall(host, id);
    if (!conversation.hasBase()) await this.loadBase(conversation);
    if ((await this.endpoint()) === null) throw chatRouteError('inference-stopped');
    this.opWall(host, id);
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    const entries = conversation.diskEntries();
    let run: { done: Promise<CompactOutcome> };
    try {
      run = host.compact(
        id,
        {
          modelId: conversation.info.modelId,
          ...(cwd === undefined ? {} : { cwd }),
          ...(entries === undefined ? {} : { entries }),
          ...(unlinkedOnly ? { unlinkedOnly: true } : {}),
        },
        conversation.contextUsed(),
      );
    } catch (error) {
      if (error instanceof AgentHostError) throw this.opRefusal(host, id, error);
      throw error;
    }
    this.updateLive();
    this.busyChanged();
    void run.done.then((end) => {
      this.updateLive();
      this.scheduleState();
      this.busyChanged();
      this.answerEnded(conversation, end);
    });
    return {};
  }

  /**
   * Recap: the agent writes where things stand. Answers once the wait started (a cold conversation loads inside it, and
   * the recap is a model call on the local engine); its state and its end ride the conversation's `recap` events.
   * Refused while a turn, a wake, a history op or another recap is live, and while the engine is stopped. A workflow
   * run, a helper or a command does not refuse it: it only reads.
   */
  async recap(id: string, unlinkedOnly = false): Promise<Record<string, never>> {
    this.assertOpen();
    const conversation = await this.known(id);
    this.assertNotIsolatedExternal(id);
    const mode = conversation.info.mode;
    let cwd: string | undefined;
    if (mode === 'work') {
      const problem = await this.folderState(conversation);
      if (problem !== null) throw cwdError(problem);
      cwd = conversation.info.cwd ?? undefined;
    } else {
      await this.assertChatReady();
    }
    const host = this.hosts[mode];
    await host.settled();
    if (host.isBusy(id) || this.deleting.has(id) || this.rewinding.has(id)) throw chatRouteError('conversation-busy');
    if (!conversation.hasBase()) await this.loadBase(conversation);
    if ((await this.endpoint()) === null) throw chatRouteError('inference-stopped');
    if (host.isBusy(id) || this.deleting.has(id) || this.rewinding.has(id)) throw chatRouteError('conversation-busy');
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    const entries = conversation.diskEntries();
    try {
      host.recap(id, {
        modelId: conversation.info.modelId,
        ...(cwd === undefined ? {} : { cwd }),
        ...(entries === undefined ? {} : { entries }),
        ...(unlinkedOnly ? { unlinkedOnly: true } : {}),
      });
    } catch (error) {
      if (error instanceof AgentHostError) throw chatRouteError(error.code);
      throw error;
    }
    return {};
  }

  /**
   * Rewind to here, step one: what a rewind to the page's `entry` removes, read against the disk now (the entry's
   * prompt index). Chat never starts or loads the agent. Work asks the agent for its dry run (the session loaded
   * first when it is cold): the files a restore puts back. 409 `rewind-changed` when the entry there now is not the
   * page's (`ts`, the time of the entry the page holds), `rewind-not-point` for a message the agent never ran (or
   * any other row), `fork-running` or `recap-running` while a fork or a recap of it runs, `conversation-busy` while a
   * turn, engine work or another op is live, `engine-lost` while the engine restarted under commands; Work also the
   * folder's errors, `inference-stopped`, and 503 `agent-slow` for a dry run with no answer in time.
   */
  async rewindPlan(id: string, entry: number, ts: number, unlinkedOnly = false): Promise<RewindPlan> {
    this.assertOpen();
    const conversation = await this.known(id);
    const host = this.hosts[conversation.info.mode];
    await host.settled();
    this.opWall(host, id);
    if (host.engineLostTasks()) throw chatRouteError('engine-lost');
    if (!conversation.hasBase()) await this.loadBase(conversation);
    const detail = await this.opts.readSession(id);
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    this.opWall(host, id);
    const view = conversation.shownEntries();
    if (view[entry]?.ts !== ts) throw ApiError.conflict(REWIND_CHANGED, 'rewind-changed');
    const needles = needleList(this.needles());
    const target = targetOf(
      view,
      detail?.transcript ?? [],
      entry,
      (text) => redactText(text, needles),
      conversation.unsentPrompts(),
    );
    if ('refused' in target) throw ApiError.conflict(REWIND_NOT_POINT, 'rewind-not-point');
    // The agent holds one goal, the last row's: cutting that row while it is open would leave it with no strip.
    const goal = view.findLastIndex((e) => e.kind === 'goal');
    const open = view[goal];
    if (goal >= entry && open?.kind === 'goal' && open.status !== 'complete' && open.status !== 'cleared')
      throw ApiError.conflict(REWIND_GOAL, 'rewind-goal');
    const live = new Set(host.liveActivity(id).tasks.map((task) => task.id));
    const counts = rewindCounts(view, entry, live, host.stoppableRuns(id));
    const token = rewindToken(conversation, entry);
    const files =
      conversation.info.mode === 'work' ? await this.rewindFiles(conversation, target.target, unlinkedOnly) : [];
    const listed = planFiles(files, (path) => visibleText(redactText(path, needles)));
    this.rewindPlans.set(id, {
      token,
      entry,
      from: view[entry]!.ts,
      target: target.target,
      tasks: counts.tasks,
      schedules: counts.schedules,
      runs: counts.runs,
      files,
    });
    return {
      token,
      removes: { messages: counts.messages, steps: counts.steps },
      background: { commands: counts.tasks.length, schedules: counts.schedules.length, runs: counts.runs.length },
      helpers: counts.helpers,
      attachments: counts.attachments,
      ...listed,
    };
  }

  /** Work: the agent's dry run of a rewind to prompt `target`, with the checks of a commit before it starts the agent. */
  private async rewindFiles(
    conversation: Conversation,
    target: number,
    unlinkedOnly: boolean,
  ): Promise<Extract<RewindPreview, { files: unknown }>['files']> {
    const id = conversation.info.id;
    const problem = await this.folderState(conversation);
    if (problem !== null) throw cwdError(problem);
    const host = this.hosts.work;
    if ((await this.endpoint()) === null) throw chatRouteError('inference-stopped');
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    const entries = conversation.diskEntries();
    let preview: RewindPreview;
    try {
      preview = await host.rewindPreview(
        id,
        {
          modelId: conversation.info.modelId,
          ...(conversation.info.cwd === null ? {} : { cwd: conversation.info.cwd }),
          ...(entries === undefined ? {} : { entries }),
          ...(unlinkedOnly ? { unlinkedOnly: true } : {}),
        },
        target,
      );
    } catch (error) {
      if (error instanceof AgentHostError) throw this.opRefusal(host, id, error);
      throw error;
    }
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    if (!conversation.info.hot && host.isHot(id)) conversation.setInfo({ hot: true });
    if ('refused' in preview) throw ApiError.conflict(REWIND_NOT_POINT, 'rewind-not-point');
    return preview.files;
  }

  /**
   * Rewind to here, step two: the plan's rewind, while the conversation is as the plan read it (else 409
   * `rewind-changed`). Answers once the op started; it ends on the conversation's stream (`rewind`), after the cut's
   * `sync` and, in Work, the rule's mark. Refused like the plan, and while the engine is stopped. Chat has no files: a
   * mode other than `conversation` is a bad request.
   */
  async rewind(id: string, input: RewindInput, peer = false): Promise<Record<string, never>> {
    this.assertOpen();
    const conversation = await this.known(id);
    this.assertNotIsolatedExternal(id);
    const mode = conversation.info.mode;
    if (mode === 'chat' && input.mode !== 'conversation') throw ApiError.badRequest(REWIND_CHAT_FILES);
    const plan = this.rewindPlans.get(id);
    const current = (): boolean =>
      plan !== undefined && plan.token === input.token && rewindToken(conversation, plan.entry) === plan.token;
    if (!current()) throw ApiError.conflict(REWIND_CHANGED, 'rewind-changed');
    let cwd: string | undefined;
    if (mode === 'work') {
      const problem = await this.folderState(conversation);
      if (problem !== null) throw cwdError(problem);
      cwd = conversation.info.cwd ?? undefined;
    } else {
      await this.assertChatReady();
    }
    const host = this.hosts[mode];
    await host.settled();
    if ((await this.endpoint()) === null) throw chatRouteError('inference-stopped');
    this.opWall(host, id);
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    if (!current() || plan === undefined) throw ApiError.conflict(REWIND_CHANGED, 'rewind-changed');
    const entries = conversation.diskEntries();
    let run: { done: Promise<RewindHostEnd> };
    try {
      run = host.rewind(
        id,
        {
          modelId: conversation.info.modelId,
          ...(cwd === undefined ? {} : { cwd }),
          ...(entries === undefined ? {} : { entries }),
          ...(peer ? { unlinkedOnly: true } : {}),
        },
        {
          target: plan.target,
          mode: input.mode,
          tasks: plan.tasks,
          schedules: plan.schedules,
          runs: plan.runs,
          files: plan.files,
        },
      );
    } catch (error) {
      if (error instanceof AgentHostError) throw this.opRefusal(host, id, error);
      throw error;
    }
    this.rewindPlans.delete(id);
    this.rewinding.add(id);
    this.updateLive();
    this.busyChanged();
    const beforeShotFiles = input.mode === 'files' ? null : listBrowserShotFiles(this.opts.paths.browserShots, id);
    const beforeShotCalls = input.mode === 'files' ? null : new Set(this.shotSizes.get(id)?.keys() ?? []);
    void run.done.then(
      (end) => this.rewindEnded(conversation, plan, input.mode, end, beforeShotFiles, beforeShotCalls),
      () => {
        this.rewinding.delete(id);
        this.answerEnded(conversation, 'failed');
      },
    );
    return {};
  }

  /**
   * Fork: the agent copies the conversation on disk; the page opens the copy as any stored conversation (its first
   * message loads it). With `at`, up to and including the answer of the message at `at.entry`: the rewind's mapping to
   * the agent's prompt index, then the automatic continues of that answer. Work writes the copy's index line; a failed
   * write deletes the copy. Never loads the conversation. 409 `fork-changed` when the entry there now is not the page's
   * (`at.ts`, the time of the entry the page holds), `fork-not-point` for a message the agent never ran,
   * `fork-running` while a fork of it runs, `recap-running` while a recap is written, `conversation-busy` while a turn,
   * engine work or another op is live, `engine-lost` while the engine restarted under commands. A missed reply is
   * `agent-slow`, and the lists are read again; a reply that comes later lands the copy as an answered one does. A row
   * queued while the copy was made goes once the op ends, however it ended: the original did not change.
   */
  async fork(id: string, at?: { entry: number; ts: number }, unlinkedOnly = false): Promise<{ id: string }> {
    this.assertOpen();
    const conversation = await this.known(id);
    this.assertNotIsolatedExternal(id);
    const mode = conversation.info.mode;
    let cwd: string | undefined;
    if (mode === 'work') {
      const problem = await this.folderState(conversation);
      if (problem !== null) throw cwdError(problem);
      cwd = conversation.info.cwd ?? undefined;
    } else {
      await this.assertChatReady();
    }
    const host = this.hosts[mode];
    await host.settled();
    this.opWall(host, id);
    if (host.engineLostTasks()) throw chatRouteError('engine-lost');
    let target: number | null = null;
    let uiBefore = Number.POSITIVE_INFINITY;
    if (at !== undefined) {
      if (!conversation.hasBase()) await this.loadBase(conversation);
      const detail = await this.opts.readSession(id);
      if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
      const view = conversation.shownEntries();
      if (view[at.entry]?.ts !== at.ts) throw ApiError.conflict(FORK_CHANGED, 'fork-changed');
      uiBefore = forkViewEnd(view, at.entry);
      const disk = detail?.transcript ?? [];
      const needles = needleList(this.needles());
      const found = targetOf(view, disk, at.entry, (text) => redactText(text, needles), conversation.unsentPrompts());
      if ('refused' in found) throw ApiError.conflict(FORK_NOT_POINT, 'fork-not-point');
      target = answerEnd(disk, found.target);
    }
    this.opWall(host, id);
    if (cwd !== undefined) this.hold(cwd);
    this.holdForkSource(id);
    let late = false;
    try {
      let copy: string;
      try {
        copy = await host.fork(
          id,
          {
            modelId: conversation.info.modelId,
            ...(cwd === undefined ? {} : { cwd }),
            ...(unlinkedOnly ? { unlinkedOnly: true } : {}),
          },
          target,
        );
      } catch (error) {
        if (!(error instanceof AgentHostError)) throw error;
        if (error.code === 'agent-slow') {
          // Snapshot screenshots before releasing the source hold so a rewind/delete before late reply keeps them.
          const snap = snapshotBrowserShots(this.opts.paths.browserShots, id);
          this.lateForkSnapshots.set(id, [...(this.lateForkSnapshots.get(id) ?? []), snap]);
          const ui = this.uiKept(id, uiBefore);
          this.lateForkUi.set(id, [...(this.lateForkUi.get(id) ?? []), ui]);
          // Held until the late copy lands (`lateFork`); a late reply that names no copy keeps it for the app run.
          if (cwd !== undefined) {
            this.lateForkFolders.set(id, [...(this.lateForkFolders.get(id) ?? []), cwd]);
            late = true;
          }
          this.emitHost({ type: 'conversations-changed' });
          await ui;
        }
        throw this.opRefusal(host, id, error);
      }
      await this.uiCopy(copy, this.uiKept(id, uiBefore));
      await this.forkLanded(mode, id, copy, cwd, conversation.info.thinking);
      return { id: copy };
    } finally {
      this.releaseForkSource(id);
      void this.drainQueue(id, false);
      this.uiPasses.kick();
      if (cwd !== undefined && !late) this.release(cwd);
    }
  }

  private holdForkSource(id: string): void {
    this.forkSources.set(id, (this.forkSources.get(id) ?? 0) + 1);
  }

  private releaseForkSource(id: string): void {
    const next = (this.forkSources.get(id) ?? 0) - 1;
    if (next > 0) this.forkSources.set(id, next);
    else this.forkSources.delete(id);
  }

  private isForkSourceHeld(id: string): boolean {
    return (this.forkSources.get(id) ?? 0) > 0;
  }

  /**
   * Work writes the copy's index line (a failed write deletes the copy); the copy keeps the original's thinking level
   * and starts with no queue; every list is read again.
   */
  private async forkLanded(
    mode: ChatMode,
    sourceId: string,
    copy: string,
    cwd: string | undefined,
    thinking: ThinkingLevel | undefined,
    shotSnapshot?: string,
  ): Promise<void> {
    this.forking.add(copy);
    this.holdForkSource(sourceId);
    try {
      let keepIds = await this.readKeptToolCalls(mode, copy);
      if (keepIds === null) keepIds = await this.readKeptToolCalls(mode, copy);
      let copyDir: string | null = null;
      try {
        copyDir = this.sessionDir(mode, copy);
      } catch {
        copyDir = null;
      }
      const copyAlive = async (): Promise<boolean> => {
        if (this.deleting.has(copy)) return false;
        if (copyDir === null) return this.sessionPresence(mode, copy) === 'live';
        try {
          const st = await lstat(copyDir);
          return st.isDirectory() && !st.isSymbolicLink();
        } catch {
          return false;
        }
      };
      // Fail closed: never copy unfiltered screenshots when the forked transcript cannot be read.
      if (keepIds !== null && keepIds.size > 0) {
        const copied = await this.copyForkShots(shotSnapshot ?? sourceId, copy, keepIds, copyAlive);
        if (!copied) {
          if (mode === 'work') this.workDirs.delete(copy);
          else this.chatDirs.delete(copy);
          this.emitHost({ type: 'conversations-changed' });
          return;
        }
      }
      if (mode === 'work') {
        if (copyDir !== null && !(await copyAlive())) {
          this.workDirs.delete(copy);
          this.emitHost({ type: 'conversations-changed' });
          return;
        }
        try {
          await this.indexWrite((index) => index.work.push({ id: copy, createdAt: this.now() }), copy);
        } catch (error) {
          markBrowserShotsDeleting(this.opts.paths.browserShots, copy);
          await this.hosts.work.deleteSession(copy, cwd ?? '').catch(() => {});
          const state = this.sessionPresence('work', copy);
          if (state === 'deleted') finishBrowserShotsDelete(this.opts.paths.browserShots, copy);
          else if (state === 'live') unmarkBrowserShotsDeleting(this.opts.paths.browserShots, copy);
          throw error;
        }
      }
      if (thinking !== undefined) await this.composerStore.setThinking(copy, thinking).catch(() => {});
      this.emitHost({ type: 'conversations-changed' });
    } finally {
      if (shotSnapshot !== undefined) removeBrowserShotSnapshot(this.opts.paths.browserShots, shotSnapshot);
      this.releaseForkSource(sourceId);
      this.forking.delete(copy);
    }
  }

  private copyForkShots(
    sourceId: string,
    copy: string,
    keepIds: ReadonlySet<string>,
    copyAlive: () => Promise<boolean>,
  ): Promise<boolean> {
    return copyBrowserShotsAsync(this.opts.paths.browserShots, sourceId, copy, keepIds, copyAlive);
  }

  private popLateForkSnapshot(from: string): string | null {
    const snaps = this.lateForkSnapshots.get(from);
    if (snaps === undefined) return null;
    const snap = snaps.shift() ?? null;
    if (snaps.length === 0) this.lateForkSnapshots.delete(from);
    return snap;
  }

  private popLateForkUi(from: string): Promise<UiRecords> {
    const kept = this.lateForkUi.get(from);
    const ui = kept?.shift();
    if (kept?.length === 0) this.lateForkUi.delete(from);
    return ui ?? Promise.resolve(noUiRecords());
  }

  /**
   * A fork's reply that came after its soft deadline: the copy lands as an answered fork's does, in the folder the fork
   * held (the original may be gone), which it lets go once the copy is in the index.
   */
  private lateFork(mode: ChatMode, from: string, copy: string): void {
    const held = this.lateForkFolders.get(from) ?? [];
    const folder = held.shift();
    if (held.length === 0) this.lateForkFolders.delete(from);
    const snap = this.popLateForkSnapshot(from);
    const ui = this.popLateForkUi(from);
    if (this.closed) {
      if (snap !== null) removeBrowserShotSnapshot(this.opts.paths.browserShots, snap);
      return;
    }
    const original = this.conversations.get(from)?.info;
    const cwd = mode === 'work' ? (folder ?? original?.cwd ?? undefined) : undefined;
    void this.uiCopy(copy, ui)
      .then(() => this.forkLanded(mode, from, copy, cwd, original?.thinking, snap ?? undefined))
      .catch(() => {})
      .then(() => {
        void this.drainQueue(from, false);
        if (folder !== undefined) this.release(folder);
      });
  }

  private lateForkFailed(from: string): void {
    const snap = this.popLateForkSnapshot(from);
    void this.popLateForkUi(from);
    if (snap !== null) removeBrowserShotSnapshot(this.opts.paths.browserShots, snap);
    // The original may have been deleted while the copy was awaited, and its draft records kept for it.
    void this.opts.gmail?.forgetConversation(from);
    void this.opts.imessage?.forgetConversation(from);
  }

  /**
   * A history op may not start: a fork or a recap of the conversation runs (each its own reason), else a turn, engine
   * work, another op or a delete (`conversation-busy`).
   */
  private opWall(host: AgentHost, id: string): void {
    const op = host.opOf(id);
    if (op === 'fork' || this.isForkSourceHeld(id)) throw ApiError.conflict(FORK_RUNNING, 'fork-running');
    if (op === 'recap') throw ApiError.conflict(RECAP_RUNNING, 'recap-running');
    if (host.engineBusy(id) || this.deleting.has(id) || this.rewinding.has(id)) {
      throw chatRouteError('conversation-busy');
    }
  }

  /** The route error of a host op that refused: a busy one says what holds the conversation. */
  private opRefusal(host: AgentHost, id: string, error: AgentHostError): ApiError {
    if (error.code === 'conversation-busy') {
      try {
        this.opWall(host, id);
      } catch (wall) {
        if (wall instanceof ApiError) return wall;
      }
    }
    return chatRouteError(error.code);
  }

  /**
   * The Context panel: the agent's split of the context while the conversation is loaded in the running agent, else
   * the split its context record kept while that record holds, else its session folder's; the messages by kind from
   * that folder. With no record that holds, the engine's own count of the newest turn is taken when its trace rows
   * check out. When the engine sized that turn's final call message by message, every part is its exact size. The
   * threshold is the running agent's own, with the next start's beside it when a changed setting waits for that start;
   * with no agent it is the next start's.
   * Never starts or loads the agent; answers while the conversation works too.
   */
  async context(id: string): Promise<ConversationContext> {
    this.assertOpen();
    const conversation = await this.known(id);
    if (!conversation.hasBase()) await this.loadBase(conversation);
    const { mode } = conversation.info;
    const [info, record, disk] = await Promise.all([
      this.hosts[mode].contextInfo(id),
      this.contextStore.read(id),
      this.diskParts(mode, id),
    ]);
    const holds =
      record !== null &&
      recordMatches(record, conversation.shownEntries(), conversation.turnMetrics(), conversation.info.modelId);
    const live = recordParts(info);
    if (holds && live !== null) void this.contextStore.refresh(id, record.promptId, live).catch(() => {});
    const tools = disk?.tools?.count ?? null;
    const counted = holds || conversation.contextMeasured();
    if (!counted && disk !== null) await this.countFromTraces(conversation, info, tools);
    const exact = disk === null ? null : await this.exactFromTraces(conversation, disk, tools);
    const kept = holds ? record.parts : null;
    const threshold =
      live === null && kept === null && disk !== null
        ? await this.agentThreshold(mode, this.sessionDir(mode, id))
        : null;
    const used = conversation.contextUsed();
    const compacted = compactedSummary(conversation.shownEntries());
    const answer = conversationContext(
      info,
      used,
      conversation.contextMeasured(),
      kept,
      disk,
      threshold,
      exact,
      compacted,
    );
    const { parts } = answer;
    // Also when the read of the running agent failed: that agent still has the old threshold.
    const loaded = live !== null || this.hosts[mode].isLoaded(id);
    if (parts === null || (loaded && !this.hosts[mode].startsAnew())) return answer;
    const next = await this.nextThreshold(mode, conversation.info.modelId);
    if (next === null || next === parts.autoCompactPercent) return answer;
    return { ...answer, parts: { ...parts, [loaded ? 'nextCompactPercent' : 'autoCompactPercent']: next } };
  }

  /**
   * Where the agent's next start compacts a conversation of the model; null when a source of the user's own may say, or
   * while the engine does not serve the model.
   */
  private async nextThreshold(mode: ChatMode, modelId: string): Promise<number | null> {
    const [own, endpoint] = await Promise.all([this.agentThreshold(mode, null), this.endpoint()]);
    const base = endpoint?.models.find((m) => m.name === modelId)?.base;
    if (own === null || base === undefined) return null;
    const limit = autoCompactLimit(this.workSettings.autoCompactTokens, base);
    return compactsAtPercent(limit, this.windows.get(modelId) ?? null);
  }

  /** The agent's session folder of the conversation; null when it is not found. */
  private sessionDir(mode: ChatMode, id: string): string | null {
    if (mode === 'work') return this.workSessionDir(id);
    if (mode === 'personal') return this.personalSessionDir(id);
    const dir = this.chatDirs.get(id) ?? this.chatReader.scan().sessions.get(id)?.dir ?? null;
    if (dir !== null) this.chatDirs.set(id, dir);
    return dir;
  }

  private personalSessionDir(id: string): string | null {
    return this.personalFolders(id).find((dir) => existsSync(join(dir, 'summary.json'))) ?? null;
  }

  /**
   * The folders with the name `id` in the home of Personal, a half deleted one too. By the name alone: every session
   * is in the one workspace folder, and there can be many.
   */
  private personalFolders(id: string): string[] {
    if (!safeId(id)) return [];
    const root = this.personalReader.sessionsRoot;
    try {
      return readdirSync(root)
        .map((folder) => join(root, folder, id))
        .filter((dir) => existsSync(dir));
    } catch {
      return [];
    }
  }

  /** The parts the agent's session folder holds; null when the folder or its items are not found. */
  private async diskParts(mode: ChatMode, id: string): Promise<DiskContextParts | null> {
    const dir = this.sessionDir(mode, id);
    return dir === null ? null : this.contextParts.read(dir).catch(() => null);
  }

  private agentThreshold(mode: ChatMode, dir: string | null): Promise<number | null> {
    const homes = { chat: this.opts.paths.chatAgent, work: this.workHome, personal: this.personalReader.agentHome };
    const home = homes[mode];
    // Chat's agent inherits none of the app's environment, and its own overlay carries no threshold.
    const env = mode === 'work' ? (this.opts.baseEnv ?? process.env) : {};
    return this.thresholds.read(home, env, dir).catch(() => null);
  }

  /**
   * The final call of the newest turn, from the engine's trace rows when they check out (kept by the turn's prompt id).
   * Null while a turn runs, for another model, or when anything came after the turn's end.
   */
  private async newestCall(conversation: Conversation, tools: number | null): Promise<TraceCall | null> {
    const read = this.opts.readTraceCalls;
    const { id, mode, modelId } = conversation.info;
    const turn = newestTurn(conversation.shownEntries(), conversation.turnMetrics());
    if (read === undefined || turn === null || modelId === '' || this.joinMisses.get(id) === turn.promptId) return null;
    if (turn.model.toLowerCase() !== modelId.toLowerCase() || this.hosts[mode].isBusy(id)) return null;
    const kept = this.turnCalls.get(id);
    let call = kept?.promptId === turn.promptId ? kept.call : null;
    if (call === null) {
      const rows = await read(turn.query).catch(() => null);
      const found = rows === null ? null : turnCall(rows, id, turn, tools);
      if (found === null || found.promptTokens + found.outputTokens === 0) {
        // A read that failed (the worker restarting) says nothing about the rows: ask again next time.
        if (rows !== null && this.now() - turn.query.to > JOIN_SETTLE_MS) this.joinMisses.set(id, turn.promptId);
        return null;
      }
      call = found;
      this.turnCalls.set(id, { promptId: turn.promptId, call });
    }
    const probe: ContextRecord = {
      v: 1,
      promptId: turn.promptId,
      used: call.promptTokens + call.outputTokens,
      model: modelId,
      at: 0,
      parts: null,
    };
    const still =
      conversation.info.modelId === modelId &&
      !this.hosts[mode].isBusy(id) &&
      recordMatches(probe, conversation.shownEntries(), conversation.turnMetrics(), modelId);
    return still ? call : null;
  }

  /** The newest turn's count from its trace rows, kept as the context record of that turn and shown as measured. */
  private async countFromTraces(
    conversation: Conversation,
    info: SessionInfoFacts | null,
    tools: number | null,
  ): Promise<void> {
    const { id, modelId } = conversation.info;
    const promptId = conversation.turnMetrics().at(-1)?.promptId;
    const call = await this.newestCall(conversation, tools);
    if (call === null || promptId === undefined || conversation.contextMeasured()) return;
    const used = call.promptTokens + call.outputTokens;
    const record: ContextRecord = { v: 1, promptId, used, model: modelId, at: this.now(), parts: recordParts(info) };
    conversation.answerCounted(used);
    void this.contextStore.write(id, Promise.resolve(record)).catch(() => {});
  }

  /**
   * The exact parts of the newest turn's final call: the server's size file of the session is that call's, and the
   * count shown is that call's prompt plus its output. Null otherwise; the folder's estimates stand.
   */
  private async exactFromTraces(
    conversation: Conversation,
    disk: DiskContextParts,
    tools: number | null,
  ): Promise<ExactParts | null> {
    const dir = this.opts.contextSizes;
    const { id } = conversation.info;
    if (dir === undefined || disk.wire === null || !safeId(id)) return null;
    const text = await readFile(join(dir, `${id}.json`), 'utf8').catch(() => null);
    const sizes = text === null ? null : readContextSizes(text);
    if (sizes === null) return null;
    const call = await this.newestCall(conversation, tools);
    if (call === null || call.clientSession !== id) return null;
    const exact = exactParts(call, sizes, disk.wire);
    if (exact === null || !conversation.contextMeasured() || conversation.contextUsed() !== exact.used) return null;
    return exact;
  }

  /** The server's size file of a deleted conversation. */
  private async removeSizes(id: string): Promise<void> {
    this.turnCalls.delete(id);
    const dir = this.opts.contextSizes;
    if (dir === undefined || !safeId(id)) return;
    await rm(join(dir, `${id}.json`), { force: true }).catch(() => {});
  }

  /** Work: the user's Stop of one workflow run. */
  async stopRun(id: string, runId: string): Promise<Record<string, never>> {
    const conversation = await this.known(id);
    const stop = conversation.info.mode === 'work' ? await this.hosts.work.stopRun(id, runId) : 'not-live';
    if (stop === 'not-live') throw ApiError.notFound('No such run.');
    if (stop === 'rejected') throw ApiError.conflict('The run could not be stopped.');
    if (stop === 'failed') throw ApiError.unavailable('The agent could not be reached.');
    return {};
  }

  /**
   * Work: the user's Stop of one background command or monitor. 404 when the conversation holds no such live task
   * (not loaded in the running agent, ended, or a Chat conversation), 503 when the agent gives no answer in time.
   */
  async stopTask(id: string, taskId: string): Promise<Record<string, never>> {
    const conversation = await this.known(id);
    const stop = conversation.info.mode === 'work' ? await this.hosts.work.stopTask(id, taskId) : 'not-live';
    if (stop === 'not-live') throw ApiError.notFound('No such task.');
    if (stop === 'failed') throw ApiError.unavailable('The agent could not be reached.');
    return {};
  }

  /**
   * Work: the user's Stop of one of the conversation's own subagents, by its child session id. 404 when the running
   * agent holds no such running subagent for it (not loaded, ended, or a Chat conversation), 503 when the agent gives no
   * answer in time. Its end rides the conversation stream.
   */
  async stopSubagent(id: string, childId: string): Promise<Record<string, never>> {
    const conversation = await this.known(id);
    const stop = conversation.info.mode === 'work' ? await this.hosts.work.stopSubagent(id, childId) : 'not-live';
    if (stop === 'not-live') throw ApiError.notFound('No such subagent.');
    if (stop === 'failed') throw ApiError.unavailable('The agent could not be reached.');
    return {};
  }

  /**
   * Work: the user's message to one of the conversation's own running subagents, read at its next step. 404 when the
   * running agent holds no such running subagent for it, or the agent refused it as gone; every other end is a result.
   * `unlinkedOnly`: a paired peer's words (`AgentHost.messageSubagent`).
   */
  async messageSubagent(
    id: string,
    childId: string,
    text: string,
    unlinkedOnly = false,
  ): Promise<{ result: SubagentMessageResult }> {
    const conversation = await this.known(id);
    const result =
      conversation.info.mode === 'work'
        ? await this.hosts.work.messageSubagent(id, childId, text, unlinkedOnly)
        : 'gone';
    if (result === 'gone') throw ApiError.notFound('No such subagent.');
    return { result };
  }

  /**
   * Work: the Agent view of `window` on one agent the conversation started (`childId`, the attempt it shows). While the
   * agent runs, the window's `agent-entries` events on the conversation stream carry its later ops and, at its end, the
   * stored list. 404 for an agent that is not the conversation's own (a nested one included), and for a Chat
   * conversation; 409 for a third live view in one window.
   */
  async watchSubagent(id: string, childId: string, window: string): Promise<AgentWatchAnswer> {
    const conversation = await this.known(id);
    if (conversation.info.mode !== 'work' || !this.ownsChild(id, childId)) throw ApiError.notFound('No such subagent.');
    const answer = await this.hosts.work.watchAgent(id, childId, window);
    if (answer === 'too-many') throw ApiError.conflict('Two agents are open in this window. Close one first.');
    return answer;
  }

  /**
   * Work: the window's view of the agent closed. Answered the same when no view was open; 404, with the view left as it
   * is, for an agent that is not the conversation's own.
   */
  async unwatchSubagent(id: string, childId: string, window: string): Promise<Record<string, never>> {
    const conversation = await this.known(id);
    if (conversation.info.mode !== 'work' || !this.ownsChild(id, childId)) throw ApiError.notFound('No such subagent.');
    this.hosts.work.unwatchAgent(childId, window);
    return {};
  }

  /**
   * Work: the user's Delete of one schedule the conversation's transcript lists. A conversation the running agent does
   * not hold is loaded first (its folder and the engine must be there). 404 for a schedule the transcript does not list
   * as live or the agent no longer holds, and for a Chat conversation; 409 `engine-lost` while the engine restarted
   * under commands or monitors; 503 when the agent gives no answer in time. The row leaves on the conversation stream.
   */
  async deleteSchedule(id: string, scheduleId: string, unlinkedOnly = false): Promise<Record<string, never>> {
    this.assertOpen();
    const conversation = await this.known(id);
    if (conversation.info.mode !== 'work') throw ApiError.notFound('No such schedule.');
    const host = this.hosts.work;
    await host.settled();
    if (this.deleting.has(id)) throw chatRouteError('conversation-busy');
    if (host.engineLostTasks()) throw chatRouteError('engine-lost');
    if (!conversation.hasBase()) await this.loadBase(conversation);
    if (!listsSchedule(conversation.shownEntries(), scheduleId)) throw ApiError.notFound('No such schedule.');
    if (!host.isHot(id)) {
      const problem = await this.folderState(conversation);
      if (problem !== null) throw cwdError(problem);
      if ((await this.endpoint()) === null) throw chatRouteError('inference-stopped');
    }
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    if (this.deleting.has(id)) throw chatRouteError('conversation-busy');
    const cwd = conversation.info.cwd ?? undefined;
    const entries = conversation.diskEntries();
    const end = await host.deleteSchedule(id, scheduleId, {
      modelId: conversation.info.modelId,
      ...(cwd === undefined ? {} : { cwd }),
      ...(entries === undefined ? {} : { entries }),
      ...(unlinkedOnly ? { unlinkedOnly: true } : {}),
    });
    if (!conversation.info.hot && host.isHot(id)) conversation.setInfo({ hot: true });
    if (end === 'gone') throw ApiError.notFound('No such schedule.');
    if (end === 'failed') throw ApiError.unavailable('The agent could not be reached.');
    return {};
  }

  /**
   * An agent's `fill_login` asks the person on a card, in the host of the session's mode; the session is the one whose
   * `mlx_logins` holds `key`.
   */
  askLogin(mode: ChatMode, key: string, ask: LoginAsk, signal: AbortSignal): Promise<LoginAskAnswer> {
    return this.hosts[mode].askLogin(key, ask, signal);
  }

  /** What stops a `fill_login` of the session whose `mlx_logins` holds `key` (`AgentHost.loginStop`). */
  loginStop(mode: ChatMode, key: string): AbortSignal | null {
    return this.hosts[mode].loginStop(key);
  }

  /** A paired peer had the last say in the session whose `mlx_logins` holds `key` (`AgentHost.peerLed`). */
  loginsPeerLed(mode: ChatMode, key: string): boolean {
    return this.hosts[mode].peerLed(key);
  }

  /** A `fill_login` of conversation `id` that 1Password refused with its SDK switch off: its pages are told. */
  loginEnded(id: string, end: LoginEnd): void {
    this.conversations.get(id)?.loginEnd(end);
  }

  /** The person's Fill once or Deny on a sign-in card, in the host of the conversation's mode. */
  async answerLogin(id: string, interactionId: string, choice: 'fill' | 'deny'): Promise<void> {
    const conversation = await this.streamed(id);
    this.hosts[conversation.info.mode].answerLogin(id, interactionId, choice);
  }

  /**
   * An MCP form the host refused comes back as `fields`; its card stays open. Always allow on a web card (Chat or
   * Work) saves the Gmail setting first (a failed save leaves the card open), then allows the call. Chat has only web
   * and browser cards. A paired peer's answer (`peer`) makes the session the peer's before it goes to the agent
   * (`AgentHost.peerAnswers`).
   */
  async answer(
    id: string,
    interactionId: string,
    input: InteractionAnswerInput,
    peer = false,
  ): Promise<InteractionAnswerResult> {
    const conversation = await this.streamed(id);
    if (peer) this.hosts[conversation.info.mode].peerAnswers(id, interactionId);
    if ('web' in input) {
      const host = this.hosts[conversation.info.mode];
      const interaction = host.openInteractions(id).find((i) => i.id === interactionId && i.kind === 'web');
      if (interaction === undefined || interaction.kind !== 'web') {
        throw ApiError.notFound('No such request.');
      }
      if (input.web === 'always') {
        const disclosed: readonly ('gmail' | 'imessage')[] =
          interaction.readSources !== undefined && interaction.readSources.length > 0
            ? interaction.readSources
            : ['gmail'];
        const updates: Array<Promise<void>> = [];
        if (disclosed.includes('gmail') && this.opts.gmail !== undefined) {
          updates.push(this.opts.gmail.allowWebAlways().then(() => undefined));
        }
        if (disclosed.includes('imessage') && this.opts.imessage !== undefined) {
          updates.push(this.opts.imessage.allowWebAlways());
        }
        if (updates.length === 0) {
          throw ApiError.notFound('No such request.');
        }
        await Promise.all(updates);
        this.hosts.work.syncWebGuard();
      }
      host.answerWeb(id, interactionId, input.web === 'deny' ? 'deny' : 'allow');
      return {};
    }
    if ('browser' in input) {
      const host = this.hosts[conversation.info.mode];
      if (!host.openInteractions(id).some((i) => i.id === interactionId && i.kind === 'browser')) {
        throw ApiError.notFound('No such request.');
      }
      host.answerBrowser(id, interactionId, input.browser);
      return {};
    }
    if (conversation.info.mode !== 'work') throw ApiError.notFound('No such request.');
    if ('never' in input) return this.answerNever(conversation, interactionId, input.never);
    if ('mcp' in input) {
      const fields = this.hosts.work.answerElicit(id, interactionId, input);
      return fields === null ? {} : { fields };
    }
    if ('answers' in input || 'reply' in input) {
      this.hosts.work.answerQuestion(id, interactionId, input);
      return {};
    }
    if (!('optionId' in input)) {
      this.hosts.work.answerPlan(id, interactionId, input.decision, input.feedback);
      return {};
    }
    const denied = this.hosts.work.answer(id, interactionId, input.optionId, input.note);
    if (denied !== null && input.note !== undefined) await this.noteDenied(conversation, denied, input.note);
    return {};
  }

  /**
   * "Never allow" on a command card: the call is denied with the rule's note now (its mark and note row in that tick),
   * then the rule file is written. The rule's words are not in the reply's history line, only its id.
   */
  private async answerNever(
    conversation: Conversation,
    interactionId: string,
    scope: 'short' | 'exact',
  ): Promise<InteractionAnswerResult> {
    const { denied, saved } = this.hosts.work.answerNever(conversation.info.id, interactionId, scope);
    const logged = this.ruleDenied(conversation.info.id, denied);
    const kept = await saved;
    const cwd = conversation.info.cwd;
    if (cwd !== null) this.rulesChanged(cwd, kept || denied.ruleId === null ? null : denied.ruleId);
    await logged;
    if (!kept || denied.ruleId === null) return { never: { saved: false } };
    return { never: { saved: true, ruleId: denied.ruleId, words: redactText(denied.words, this.needles()) } };
  }

  /**
   * A call a never-allow rule denied: its mark, and for the conversation's own call the note row of what the agent was
   * told, in this tick; then its history line (the rule's id, never its words). A line that was not written is not an
   * error for the user.
   */
  private async ruleDenied(id: string, denied: RuleDeny): Promise<void> {
    const at = this.now();
    const child = denied.child === undefined ? {} : { child: denied.child };
    const conversation = this.conversations.get(id);
    const cwd = conversation?.info.cwd ?? null;
    conversation?.permissionMark({
      kind: 'denied',
      at,
      toolCallId: denied.toolCallId,
      access: denied.access,
      by: 'rule',
      ...(denied.ruleId === null
        ? { words: null }
        : { ruleId: denied.ruleId, words: cwd === null ? null : this.never.wordsOf(cwd, denied.ruleId) }),
      card: denied.card,
      ...child,
    });
    if (denied.child === undefined && denied.noted) conversation?.noteSent(neverNote(denied.words));
    if (denied.ruleId === null) return;
    await this.permissionLog
      .append(id, {
        kind: 'denied',
        at,
        toolCallId: denied.toolCallId,
        access: denied.access,
        by: 'rule',
        ruleId: denied.ruleId,
        ...child,
      })
      .catch(() => {});
  }

  /**
   * The rules of a folder changed: every loaded conversation of it gets the new count, and a rule that is gone makes
   * its marks read "rule removed".
   */
  private rulesChanged(cwd: string, gone: string | null): void {
    const key = folderKey(cwd);
    for (const conversation of this.conversations.values()) {
      const own = conversation.info.cwd;
      if (conversation.info.mode !== 'work' || own === null || folderKey(own) !== key) continue;
      if (gone !== null) conversation.ruleGone(gone);
      this.setRuleCount(conversation, this.never.rulesOf(own).length);
    }
  }

  private setRuleCount(conversation: Conversation, count: number): void {
    if ((conversation.info.neverRules ?? 0) === count) return;
    const info = { ...conversation.info };
    delete info.neverRules;
    conversation.info = info;
    conversation.setInfo(count === 0 ? {} : { neverRules: count });
  }

  /** Work: the never-allow rules of the conversation's folder, oldest first. 404 for a Chat conversation. */
  async neverRules(id: string): Promise<NeverRulesResponse> {
    const conversation = await this.known(id);
    const cwd = conversation.info.cwd;
    if (conversation.info.mode !== 'work' || cwd === null) throw ApiError.notFound('No such conversation.');
    await this.never.ready();
    const needles = this.needles();
    return {
      folder: cwd,
      rules: this.never.rulesOf(cwd).map((rule) => ({
        id: rule.id,
        words: redactText(rule.words.join(' '), needles),
        at: rule.at,
      })),
    };
  }

  /** Work: removes a never-allow rule of the conversation's folder; its marks read "rule removed" from now on. */
  async removeNeverRule(id: string, ruleId: string): Promise<Record<string, never>> {
    const conversation = await this.known(id);
    const cwd = conversation.info.cwd;
    if (conversation.info.mode !== 'work' || cwd === null) throw ApiError.notFound('No such conversation.');
    await this.never.ready();
    const removed = await this.never.remove(cwd, ruleId);
    if (removed === 'not-found') throw ApiError.notFound('No such rule.');
    if (removed === 'failed') throw ApiError.internal('The rule was not removed.');
    this.rulesChanged(cwd, ruleId);
    return {};
  }

  /**
   * A call denied with a note: its mark, and the note row for the conversation's own call (a helper's note is in the
   * helper's session), in the tick of the reply so the row sits under its call; then its history line. The agent
   * sends no live copy of the note. A line that was not written is not an error for the user.
   */
  private async noteDenied(conversation: Conversation, denied: NoteDeny, note: string): Promise<void> {
    const at = this.now();
    const child = denied.child === undefined ? {} : { child: denied.child };
    conversation.permissionMark({
      kind: 'denied',
      at,
      toolCallId: denied.toolCallId,
      access: denied.access,
      by: 'note',
      card: denied.card,
      ...child,
    });
    if (denied.child === undefined) conversation.noteSent(note);
    await this.permissionLog
      .append(conversation.info.id, {
        kind: 'denied',
        at,
        toolCallId: denied.toolCallId,
        access: denied.access,
        by: 'note',
        ...child,
      })
      .catch(() => {});
  }

  /** An MCP card closed, or a page opened from one is done: its line, live now and in the history file (never a typed value). */
  private mcpClosed(id: string, closed: McpClosed): void {
    const line = {
      kind: 'mcp' as const,
      at: this.now(),
      server: storedServer(closed.server),
      mode: closed.mode,
      outcome: closed.outcome,
    };
    this.conversations.get(id)?.permissionMark(line);
    void this.permissionLog.append(id, line).catch(() => {});
  }

  /** The permission mode of a conversation now. */
  modeOf(id: string): PermissionMode {
    return this.permissionModes.get(id) ?? 'ask';
  }

  /**
   * The permission mode of a Work conversation, from the user's pick in the app's window: the only way up, and only
   * when the page sent it as a move up (`up`: its confirm). A move down is applied in this tick and is never queued; a
   * move up runs on the permission chain and is refused when a move down, or a pick of a lower mode while it waits,
   * came after it was sent. A target below the mode is a move down whatever `up` says. `temp`: the temp folder the
   * confirm named; a move up to Auto whose confirm did not name the temp folder Auto covers is refused. A paired peer's
   * move (`peer`), up or down, makes the session the peer's before the new mode takes effect (`AgentHost.peerSetsMode`),
   * and its move to Bypass answers the open cards as the peer's answers (`AgentHost.peerAnswers`).
   */
  setPermissionMode(
    id: string,
    target: PermissionMode,
    up: boolean,
    temp: string | null = null,
    peer = false,
  ): Promise<{ mode: PermissionMode }> {
    if (MODE_RANK[target] < MODE_RANK[this.modeOf(id)]) return this.moveDown(id, target, peer);
    const pending = this.raising.get(id) ?? [];
    if (!up && MODE_RANK[target] > MODE_RANK[this.modeOf(id)]) return this.notUp(id, pending.length > 0);
    if (pending.some((raised) => MODE_RANK[raised] > MODE_RANK[target])) {
      // A pick at or below the mode while a higher move up waits calls that move back: it is refused at its next check.
      this.permissionEpoch.set(id, this.epochOf(id) + 1);
      if (MODE_RANK[target] === MODE_RANK[this.modeOf(id)]) return this.stay(id);
    }
    const epoch = this.epochOf(id);
    pending.push(target);
    this.raising.set(id, pending);
    const settled = (): void => {
      const at = pending.indexOf(target);
      if (at >= 0) pending.splice(at, 1);
      if (pending.length === 0 && this.raising.get(id) === pending) this.raising.delete(id);
    };
    const run = (): Promise<{ mode: PermissionMode }> =>
      this.raise(id, target, epoch, temp, 'user', peer).finally(settled);
    const next = this.permissionChain.then(run, run);
    this.permissionChain = next.catch(() => {});
    return next;
  }

  private async stay(id: string): Promise<{ mode: PermissionMode }> {
    const conversation = this.conversations.get(id);
    if (conversation === undefined || conversation.info.mode !== 'work' || this.deleting.has(id)) {
      throw ApiError.notFound('No such conversation.');
    }
    return { mode: this.modeOf(id) };
  }

  /**
   * A pick sent as a move down to a mode above the conversation's: the page still showed an older, higher mode. It
   * never moves the mode up; like a move down it calls back a move up that waits (in this tick), then it is 409.
   */
  private async notUp(id: string, raising: boolean): Promise<never> {
    if (raising) this.permissionEpoch.set(id, this.epochOf(id) + 1);
    this.assertOpen();
    const conversation = await this.known(id);
    if (conversation.info.mode !== 'work') throw ApiError.badRequest('Permission mode is for Work only.');
    if (this.deleting.has(id) || this.conversations.get(id) !== conversation) {
      throw ApiError.notFound('No such conversation.');
    }
    throw modeChanged();
  }

  private epochOf(id: string): number {
    return this.permissionEpoch.get(id) ?? 0;
  }

  private async moveDown(id: string, target: PermissionMode, peer = false): Promise<{ mode: PermissionMode }> {
    const conversation = this.conversations.get(id);
    if (conversation === undefined || conversation.info.mode !== 'work' || this.deleting.has(id)) {
      throw ApiError.notFound('No such conversation.');
    }
    if (peer) this.hosts.work.peerSetsMode(id);
    this.lower(conversation, target, 'user');
    return { mode: target };
  }

  private async raise(
    id: string,
    target: PermissionMode,
    epoch: number,
    temp: string | null,
    by: 'user' | 'default' = 'user',
    peer = false,
  ): Promise<{ mode: PermissionMode }> {
    this.assertOpen();
    const conversation = await this.known(id);
    if (conversation.info.mode !== 'work') throw ApiError.badRequest('Permission mode is for Work only.');
    const gone = (): boolean => this.deleting.has(id) || this.conversations.get(id) !== conversation;
    if (gone()) throw ApiError.notFound('No such conversation.');
    if (this.epochOf(id) !== epoch) throw modeChanged();
    const from = this.modeOf(id);
    if (MODE_RANK[target] <= MODE_RANK[from]) return { mode: from };
    const covered = target === 'auto' ? this.tempOf(conversation) : null;
    if (covered !== null && temp !== covered) {
      throw new ApiError('E_CONFLICT', 'The Auto text did not name the temp folder.', 'temp-unnamed');
    }
    const gated = from === 'ask' && target === 'auto';
    // Only permission and plan cards block: a question offers no "always" answer.
    const cardOpen = (): ApiError | null =>
      gated && this.hosts.work.openInteractions(id).some((item) => item.kind === 'permission' || item.kind === 'plan')
        ? new ApiError('E_CONFLICT', 'Answer the open request first.', 'card-open')
        : null;
    const open = cardOpen();
    if (open !== null) throw open;
    const problem = await this.folderState(conversation);
    if (problem !== null) throw cwdError(problem);
    const place = this.settingsPlace(conversation);
    const [prints, hooks] = await Promise.all([
      settingsPrints(place),
      from === 'ask' ? findUserHooks(place) : Promise.resolve(conversation.info.userHooks === true),
    ]);
    if (gone()) throw ApiError.notFound('No such conversation.');
    if (this.epochOf(id) !== epoch) throw modeChanged();
    const late = cardOpen();
    if (late !== null) throw late;
    if (from !== 'ask') await this.settingsChanged(conversation, prints);
    if (gone()) throw ApiError.notFound('No such conversation.');
    if (from === 'ask') this.setUserHooks(conversation, hooks);
    const line: PermissionLine = {
      kind: 'mode',
      at: this.now(),
      mode: target,
      from: this.logged.get(id) ?? 'ask',
      by,
      prints,
    };
    if (target === 'auto' && this.hosts.work.editsGranted(id)) line.editsUnasked = true;
    if (hooks) line.userHooks = true;
    if (covered !== null) line.temp = true;
    try {
      await this.permissionLog.append(id, line);
    } catch {
      if (gone()) throw ApiError.notFound('No such conversation.');
      throw new ApiError('E_UNAVAILABLE', 'The permission mode could not be changed.');
    }
    if (gone()) throw ApiError.notFound('No such conversation.');
    this.logged.set(id, target);
    if (this.epochOf(id) !== epoch) {
      conversation.permissionMark(markOf(line, place));
      throw modeChanged();
    }
    const opened = cardOpen();
    if (opened !== null) {
      // A card opened while the line was written: it offers "always" answers, so Auto is refused and the record closed.
      const back: PermissionLine = { kind: 'mode', at: this.now(), mode: 'ask', from: target, by: 'user' };
      this.logged.set(id, 'ask');
      conversation.permissionMark(markOf(line, place));
      conversation.permissionMark(markOf(back, place));
      await this.permissionLog.append(id, back).catch(() => {});
      throw opened;
    }
    if (peer) this.hosts.work.peerSetsMode(id);
    this.permissionModes.set(id, target === 'auto' ? 'auto' : 'bypass');
    this.settingsBase.set(id, prints);
    conversation.setInfo({ permissionMode: target });
    conversation.permissionMark(markOf(line, place));
    this.scheduleState();
    if (target === 'bypass') {
      const cards = this.hosts.work.openInteractions(id);
      await this.allowOpenCards(conversation, cards, epoch, peer);
    }
    return { mode: this.modeOf(id) };
  }

  /**
   * The move to Bypass answers each open permission card it covers, one at a time: its history line, then the
   * reply, then its mark. A card that offers neither `allow-once` nor `reject-once` is withdrawn; a plan card, a
   * card with `reject-once` only, and a helper `mlx_web` card waiting for post-mail consent stay. A browser card is
   * decided again as a new request of its call in Bypass ({@link AgentHost.allowOpenBrowser}). A failed line moves
   * the conversation to Ask; a move down stops the loop. A paired peer's move (`peer`) makes the session the peer's
   * before it answers or withdraws a card, as its own answer would.
   */
  private async allowOpenCards(
    conversation: Conversation,
    cards: Interaction[],
    epoch: number,
    peer: boolean,
  ): Promise<void> {
    const id = conversation.info.id;
    const host = this.hosts.work;
    for (const card of cards) {
      if (card.kind === 'browser') {
        if (peer) host.peerAnswers(id, card.id);
        await host.allowOpenBrowser(id, card.id);
        if (this.epochOf(id) !== epoch || this.modeOf(id) !== 'bypass') return;
        continue;
      }
      if (card.kind !== 'permission') continue;
      const once = card.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID);
      if (!once && !card.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID)) {
        if (peer) host.peerAnswers(id, card.id);
        host.withdrawOpen(id, card.id);
        continue;
      }
      if (!once) continue;
      if (!host.canAllowOpen(id, card.id)) continue;
      if (peer) host.peerAnswers(id, card.id);
      const mark: AllowedMark = {
        kind: 'allowed',
        at: this.now(),
        mode: 'bypass',
        toolCallId: card.toolCallId,
        access: card.access,
        card: { ...card, options: [] },
        ...host.openChild(id, card.id),
      };
      try {
        await this.permissionLog.append(id, {
          kind: 'allowed',
          at: mark.at,
          mode: 'bypass',
          toolCallId: mark.toolCallId,
          access: mark.access,
          ...(mark.child !== undefined ? { child: mark.child } : {}),
        });
      } catch {
        if (this.modeOf(id) !== 'ask') this.lower(conversation, 'ask', 'record-failed');
        return;
      }
      if (this.epochOf(id) !== epoch || this.modeOf(id) !== 'bypass') {
        this.modeWithdrawn(id, mark);
        return;
      }
      if (host.allowOpen(id, card.id)) conversation.permissionMark(mark);
      else this.modeWithdrawn(id, mark);
    }
  }

  /**
   * A move down, by the user or by the app (`record-failed`): memory, the epoch, the info and the host state in this
   * tick, so the next request is decided under the new mode at once; the settings check, the mode line and its mark
   * follow on the permission chain (a failed line is ignored).
   */
  private lower(conversation: Conversation, target: PermissionMode, by: 'user' | 'record-failed'): void {
    const id = conversation.info.id;
    this.permissionEpoch.set(id, this.epochOf(id) + 1);
    if (target === 'ask') this.permissionModes.delete(id);
    else this.permissionModes.set(id, target === 'auto' ? 'auto' : 'bypass');
    conversation.setInfo({ permissionMode: target });
    this.scheduleState();
    const run = async (): Promise<void> => {
      const place = this.settingsPlace(conversation);
      const prints = await settingsPrints(place).catch(() => null);
      if (prints !== null) await this.settingsChanged(conversation, prints);
      if (this.modeOf(id) === 'ask') this.settingsBase.delete(id);
      const line: PermissionLine = {
        kind: 'mode',
        at: this.now(),
        mode: target,
        from: this.logged.get(id) ?? 'ask',
        by,
      };
      if (prints !== null) line.prints = prints;
      if (target === 'auto' && this.tempOf(conversation) !== null) line.temp = true;
      if (this.conversations.get(id) === conversation) this.logged.set(id, target);
      conversation.permissionMark(markOf(line, place));
      await this.permissionLog.append(id, line).catch(() => {});
    };
    const next = this.permissionChain.then(run, run);
    this.permissionChain = next.catch(() => {});
  }

  /** A print differs from the base: a `settings` mark that names those files, and the prints are the next base. */
  private async settingsChanged(conversation: Conversation, prints: SettingsPrints): Promise<void> {
    const id = conversation.info.id;
    const base = this.settingsBase.get(id);
    if (base === undefined) return;
    const changed = changedSettings(base, prints);
    if (changed.length === 0) return;
    this.settingsBase.set(id, prints);
    const line: PermissionLine = { kind: 'settings', at: this.now(), prints, changed };
    conversation.permissionMark(markOf(line, this.settingsPlace(conversation)));
    await this.permissionLog.append(id, line).catch(() => {});
  }

  private async compareSettings(conversation: Conversation): Promise<void> {
    if (!this.settingsBase.has(conversation.info.id)) return;
    await this.settingsChanged(conversation, await settingsPrints(this.settingsPlace(conversation)));
  }

  /**
   * Auto or Bypass allowed a call: its history line first. A line that was not written moves the conversation to
   * Ask, and the host decides the request again under it. The thread mark follows from the host in the tick of the
   * reply (`modeMarked`).
   */
  private async modeAllowed(id: string, mark: AllowedMark): Promise<boolean> {
    const conversation = this.conversations.get(id);
    if (conversation === undefined || conversation.info.mode !== 'work' || this.modeOf(id) !== mark.mode) return false;
    try {
      await this.permissionLog.append(id, {
        kind: 'allowed',
        at: mark.at,
        mode: mark.mode,
        toolCallId: mark.toolCallId,
        access: mark.access,
        ...(mark.temp === true ? { temp: true as const } : {}),
        ...(mark.child !== undefined ? { child: mark.child } : {}),
      });
    } catch {
      if (this.modeOf(id) !== 'ask' && this.conversations.get(id) === conversation) {
        this.lower(conversation, 'ask', 'record-failed');
      }
      return false;
    }
    return this.conversations.get(id) === conversation;
  }

  private modeMarked(id: string, mark: AllowedMark): void {
    const conversation = this.conversations.get(id);
    if (conversation !== undefined && conversation.info.mode === 'work') conversation.permissionMark(mark);
  }

  /** A written allowed line whose call got no allow: a `withdrawn` line, best effort, so a reload does not list it. */
  private modeWithdrawn(id: string, mark: AllowedMark): void {
    if (this.conversations.get(id)?.info.mode !== 'work') return;
    void this.permissionLog
      .append(id, { kind: 'withdrawn', at: this.now(), of: mark.at, toolCallId: mark.toolCallId })
      .catch(() => {});
  }

  /**
   * A Work session (re)started: it reads hot (a soft load that landed after its op gave up has no op to say so), the
   * settings check while the mode is not Ask, and the user's hooks again.
   */
  private async sessionReady(id: string): Promise<void> {
    const conversation = this.conversations.get(id);
    if (conversation === undefined || conversation.info.mode !== 'work') return;
    if (!conversation.info.hot && this.hosts.work.isHot(id)) conversation.setInfo({ hot: true });
    if (this.modeOf(id) !== 'ask') await this.compareSettings(conversation);
    await this.refreshUserHooks(conversation);
  }

  private async refreshUserHooks(conversation: Conversation): Promise<void> {
    if (conversation.info.mode !== 'work' || conversation.info.cwd === null) return;
    const found = await findUserHooks(this.settingsPlace(conversation)).catch(() => true);
    this.setUserHooks(conversation, found);
  }

  private setUserHooks(conversation: Conversation, found: boolean): void {
    if ((conversation.info.userHooks === true) === found) return;
    const info = { ...conversation.info };
    delete info.userHooks;
    conversation.info = info;
    conversation.setInfo(found ? { userHooks: true } : {});
  }

  /** The temp folder Auto covers in this conversation, as people type it; null when its Work folder holds it. */
  private tempOf(conversation: Conversation): string | null {
    const cwd = conversation.info.cwd;
    if (cwd === null) return null;
    return typedTop(tempRoots({ cwd, home: this.home, temp: this.tempRoots })[0]);
  }

  private settingsPlace(conversation: Conversation): SettingsPlace {
    return { home: this.home, agentHome: this.workHome, cwd: conversation.info.cwd ?? this.home };
  }

  /**
   * The record of a Work conversation, read once per app run. A last mode line other than Ask is history from an
   * earlier run: the settings are compared with the last print and a line to Ask (`restart`) is added. Nothing here
   * can move the mode: it is never read from the file.
   */
  private async loadMarks(conversation: Conversation): Promise<void> {
    if (conversation.info.mode !== 'work' || conversation.marksLoaded) return;
    conversation.marksLoaded = true;
    const id = conversation.info.id;
    const [lines] = await Promise.all([this.permissionLog.read(id), this.never.ready()]);
    const place = this.settingsPlace(conversation);
    const cwd = conversation.info.cwd;
    const words = (ruleId: string): string | null => (cwd === null ? null : this.never.wordsOf(cwd, ruleId));
    for (const line of lines) conversation.permissionMark(markOf(line, place, words));
    const rules = cwd === null ? 0 : this.never.rulesOf(cwd).length;
    if (rules > 0) conversation.info = { ...conversation.info, neverRules: rules };
    let last: PermissionMode = 'ask';
    let base: SettingsPrints | undefined;
    for (const line of lines) {
      if (line.kind === 'mode') last = line.mode;
      if ((line.kind === 'mode' || line.kind === 'settings') && line.prints !== undefined) base = line.prints;
    }
    if (last === 'ask' || this.modeOf(id) !== 'ask') return;
    if (base !== undefined) {
      const prints = await settingsPrints(place);
      const keys = changedSettings(base, prints);
      if (keys.length > 0) {
        const changed: PermissionLine = { kind: 'settings', at: this.now(), prints, changed: keys };
        conversation.permissionMark(markOf(changed, place));
        await this.permissionLog.append(id, changed).catch(() => {});
      }
    }
    const restart: PermissionLine = { kind: 'mode', at: this.now(), mode: 'ask', from: last, by: 'restart' };
    this.logged.set(id, 'ask');
    conversation.permissionMark(markOf(restart, place));
    await this.permissionLog.append(id, restart).catch(() => {});
  }

  async patch(id: string, input: PatchConversationInput): Promise<ConversationInfo> {
    const conversation = await this.known(id);
    const mode = conversation.info.mode;
    const host = this.hosts[mode];
    if ('thinking' in input) return this.setThinking(conversation, input.thinking);
    if ('perfMetrics' in input) return this.setPerfMetrics(conversation, input.perfMetrics);
    await host.settled();
    if (host.isBusy(id) || this.deleting.has(id) || this.rewinding.has(id)) throw chatRouteError('conversation-busy');
    // A workflow run's helpers and a subagent use the conversation's model: a change waits for them. A command does not.
    if (!('title' in input) && host.engineBusy(id)) throw chatRouteError('conversation-busy');
    if ('title' in input) {
      const title = validateRenameTitle(input.title);
      if (host.isHot(id)) await host.rename(id, title);
      else renameSession(mode === 'chat' ? this.chatReader : this.workReader, id, title);
      conversation.setInfo({ title, updatedAt: this.now() });
      this.originChanged(id, title);
      this.emitHost({ type: 'conversations-changed' });
      return conversation.publicInfo();
    }
    const modelId = input.modelId;
    if (host.isHot(id)) {
      await host.setModel(id, modelId);
    } else {
      const offered = await host.offers(modelId);
      if (this.deleting.has(id)) throw chatRouteError('conversation-busy');
      if (!offered) throw chatRouteError('model-unavailable');
      if (this.opts.browser !== undefined) void this.servedImages(modelId);
    }
    if (modelId !== conversation.info.modelId) {
      if (!conversation.hasBase()) await this.loadBase(conversation);
      conversation.modelSwitch(modelId);
      const level = conversation.info.thinking;
      const stepped = this.levelOn(level, modelId);
      if (stepped !== level && stepped !== undefined) {
        await this.composerStore.setThinking(id, stepped).catch(() => {});
        conversation.setInfo({ modelId, thinking: stepped });
      } else {
        conversation.setInfo({ modelId });
      }
      conversation.clearNotice('thinking-not-set');
    }
    return conversation.publicInfo();
  }

  /**
   * The conversation's thinking level, stored in its composer file. Taken while an answer runs too: the host sets it
   * before the next answer.
   */
  private async setThinking(conversation: Conversation, level: ThinkingLevel): Promise<ConversationInfo> {
    const id = conversation.info.id;
    if (this.deleting.has(id)) throw chatRouteError('conversation-busy');
    await this.composerStore.setThinking(id, level);
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    conversation.setInfo({ thinking: level });
    conversation.clearNotice('thinking-not-set');
    return conversation.publicInfo();
  }

  /**
   * Opt-in detailed per-turn perf metrics for this conversation, stored in its composer file and synced to the local
   * engine (including active Work subagents). Allowed while busy; never fails if the engine is unreachable or older.
   */
  private async setPerfMetrics(conversation: Conversation, enabled: boolean): Promise<ConversationInfo> {
    const id = conversation.info.id;
    if (this.deleting.has(id)) throw chatRouteError('conversation-busy');
    await this.composerStore.setPerfMetrics(id, enabled);
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    conversation.setInfo({ perfMetrics: enabled });
    const host = this.hosts[conversation.info.mode];
    host.setSessionPerfMetrics(id, enabled);
    const ids = [id, ...host.activeChildSessionIds(id)];
    await host.syncPerfMetrics(ids, enabled).catch(() => {});
    return conversation.publicInfo();
  }

  /**
   * The level a conversation keeps on `modelId`: stepped to one the model lists (nearest below, else its default)
   * when an agent listed the model's levels; as it is otherwise.
   */
  private levelOn(level: ThinkingLevel | undefined, modelId: string): ThinkingLevel | undefined {
    const thinking = this.levels.get(modelId);
    return level === undefined || thinking === undefined || thinking === null ? level : stepLevel(level, thinking);
  }

  async delete(id: string): Promise<Record<string, never>> {
    const conversation = await this.known(id);
    if (conversation.info.mode === 'work') return this.deleteWork(conversation);
    const host = this.hosts.chat;
    await host.settled();
    if (
      host.isWorking(id) ||
      this.deleting.has(id) ||
      this.rewinding.has(id) ||
      this.forking.has(id) ||
      this.isForkSourceHeld(id)
    ) {
      throw chatRouteError('conversation-busy');
    }
    this.deleting.add(id);
    const markedShots = markBrowserShotsDeleting(this.opts.paths.browserShots, id);
    let sessionDeleted = false;
    let shotsDeleted = false;
    try {
      await this.opts.gmail?.leaveConversation(id);
      await this.opts.imessage?.leaveConversation(id);
      if (host.isHot(id) || (await this.agentCanStart(host))) await host.deleteSession(id, '');
      else {
        this.deleteCold(id);
        host.forgetSession(id);
      }
      sessionDeleted = true;
      await removeChatPromptHistory(this.opts.paths);
      await this.forgetQueue(id);
      await this.contextStore.remove(id).catch(() => {});
      await this.opts.gmail?.forgetConversation(id);
      await this.opts.imessage?.forgetConversation(id);
      for (const [guid, mapped] of this.remoteControlChats) {
        if (mapped === id) this.remoteControlChats.delete(guid);
      }
      if (this.isolatedExternalConversations.delete(id)) {
        await this.persistIsolatedExternalConversations().catch(() => {});
      }
      await this.removeSizes(id);
      conversation.gone('deleted');
      this.uiForget(id);
      this.opts.notices?.deleted(id);
      this.conversations.delete(id);
      this.livePictures.keep(id);
      this.shotSizes.delete(id);
      shotsDeleted = finishBrowserShotsDelete(this.opts.paths.browserShots, id);
      this.unstored.delete(id);
      this.hostStarts.delete(id);
      this.originChanged(id, null);
      this.emitHost({ type: 'conversations-changed' });
      return {};
    } catch (error) {
      if (markedShots && !sessionDeleted) {
        const state = this.sessionPresence('chat', id);
        if (state === 'live') unmarkBrowserShotsDeleting(this.opts.paths.browserShots, id);
        else if (state === 'deleted') finishBrowserShotsDelete(this.opts.paths.browserShots, id);
      }
      throw error;
    } finally {
      if (sessionDeleted && !shotsDeleted) finishBrowserShotsDelete(this.opts.paths.browserShots, id);
      this.deleting.delete(id);
    }
  }

  /**
   * Frees the engine's memory: the resident chat model is unloaded, and it loads again on the next message. Refused
   * while an answer, a wake turn, a workflow run or a helper is live in Chat or Work, or the engine loads a model. A
   * command or monitor does not use the engine and does not refuse it.
   */
  async unloadModels(): Promise<{ unloaded: string[] }> {
    this.assertOpen();
    const endpoint = await this.endpoint();
    if (endpoint === null) throw chatRouteError('inference-stopped');
    const loading = await this.engineLoading(endpoint.pid);
    if (loading.length > 0 || this.liveWork() > 0) throw chatRouteError('engine-busy');
    const answer = await unloadModels(endpoint, { maxMs: this.opts.unloadMaxMs ?? UNLOAD_MAX_MS });
    if (answer === 'busy') throw chatRouteError('engine-busy');
    if (typeof answer === 'string') throw chatRouteError('inference-failed');
    this.unloaded = { pid: endpoint.pid, names: new Set(answer.unloaded), at: this.now() };
    this.scheduleState();
    return answer;
  }

  /** Turns in flight and background engine work, over every mode, a background run of Personal with them. */
  private liveWork(): number {
    const own = this.hosts.personal.hasTurns() ? 1 : 0;
    return LISTED_MODES.reduce((n, mode) => {
      const state = this.hosts[mode].modeState();
      return n + state.turnsInFlight + state.background;
    }, own);
  }

  async agentAction(input: AgentActionInput): Promise<ChatHostState> {
    this.assertOpen();
    if (input.action === 'restart') {
      const modes: readonly ChatMode[] = input.mode === undefined ? CHAT_MODES : [input.mode];
      for (const mode of modes) await this.hosts[mode].restart();
    } else if (this.install !== 'running') {
      const run = this.opts.installAgent;
      this.install = run === undefined ? 'failed' : 'running';
      if (run !== undefined) {
        void run().then(
          () => this.installDone('idle'),
          () => this.installDone('failed'),
        );
      }
    }
    this.scheduleState();
    return this.state();
  }

  /**
   * A Work delete always goes through the agent, which also drops the session from its search index; the session
   * writer is never used for a Work session. A host that cannot start deletes nothing.
   */
  private async deleteWork(conversation: Conversation): Promise<Record<string, never>> {
    const id = conversation.info.id;
    const host = this.hosts.work;
    await host.settled();
    if (
      host.isWorking(id) ||
      this.deleting.has(id) ||
      this.rewinding.has(id) ||
      this.forking.has(id) ||
      this.isForkSourceHeld(id)
    ) {
      throw chatRouteError('conversation-busy');
    }
    this.deleting.add(id);
    const markedShots = markBrowserShotsDeleting(this.opts.paths.browserShots, id);
    let sessionDeleted = false;
    let shotsDeleted = false;
    try {
      await this.opts.gmail?.leaveConversation(id);
      await this.opts.imessage?.leaveConversation(id);
      await host.deleteSession(id, conversation.info.cwd ?? '');
      sessionDeleted = true;
      await this.indexWrite((index) => {
        index.work = index.work.filter((entry) => entry.id !== id);
      });
      this.permissionModes.delete(id);
      this.permissionEpoch.delete(id);
      this.draft.forget(id);
      this.logged.delete(id);
      this.settingsBase.delete(id);
      await this.permissionLog.remove(id).catch(() => {});
      await removeSessionPdfs(this.opts.paths.workPdf, id).catch(() => {});
      await this.forgetQueue(id);
      await this.contextStore.remove(id).catch(() => {});
      await this.opts.gmail?.forgetConversation(id);
      await this.opts.imessage?.forgetConversation(id);
      if (this.isolatedExternalConversations.delete(id)) {
        await this.persistIsolatedExternalConversations().catch(() => {});
      }
      await this.removeSizes(id);
      conversation.gone('deleted');
      this.uiForget(id);
      this.opts.notices?.deleted(id);
      this.conversations.delete(id);
      this.livePictures.keep(id);
      this.shotSizes.delete(id);
      shotsDeleted = finishBrowserShotsDelete(this.opts.paths.browserShots, id);
      this.unstored.delete(id);
      this.hostStarts.delete(id);
      this.originChanged(id, null);
      const cwd = conversation.info.cwd;
      if (cwd !== null && this.isScratchFolder(cwd) && !this.cwdInUse(cwd, id)) await this.removeScratch(cwd);
      this.emitHost({ type: 'conversations-changed' });
      return {};
    } catch (error) {
      if (markedShots && !sessionDeleted) {
        const state = this.sessionPresence('work', id);
        if (state === 'live') unmarkBrowserShotsDeleting(this.opts.paths.browserShots, id);
        else if (state === 'deleted') finishBrowserShotsDelete(this.opts.paths.browserShots, id);
      }
      throw error;
    } finally {
      if (sessionDeleted && !shotsDeleted) finishBrowserShotsDelete(this.opts.paths.browserShots, id);
      this.deleting.delete(id);
    }
  }

  /**
   * Another Work conversation runs in `cwd`: one this service holds, one a create or a fork is opening, or a session
   * of the Work index on disk.
   */
  private cwdInUse(cwd: string, except?: string): boolean {
    if (this.holdsCwd(cwd, except) || (this.opening.get(cwd) ?? 0) > 0) return true;
    const sessions = this.workReader.scan().sessions;
    for (const entry of readWorkIndexSync(this.opts.paths.conversations).work) {
      if (entry.id !== except && sessions.get(entry.id)?.summary.cwd === cwd) return true;
    }
    return false;
  }

  // ── streams ──────────────────────────────────────────────────────────────────────────────────────────────────────

  /** `origin`: whose screen reads the stream. */
  watch(
    scope: ChatScope,
    send: (event: ChatHostEvent | ConversationEvent) => void,
    origin: WatchOrigin = 'local',
  ): () => void {
    if (scope.scope === 'host') return this.watchHost(send);
    return this.watchConversation(scope.conversationId, send, origin, scope.ui);
  }

  watchHost(send: (event: ChatHostEvent) => void): () => void {
    let live = true;
    let started = false;
    // Per sink: a state equal to the last one sent goes only once the floor passed; the page's relative times tick on it.
    const floorMs = 5_000;
    let lastState: string | null = null;
    let lastSent = 0;
    const sendState = (state: ChatHostState): void => {
      const json = JSON.stringify(state);
      const now = performance.now();
      if (json === lastState && now - lastSent < floorMs) return;
      lastState = json;
      lastSent = now;
      send({ type: 'state', state });
    };
    const sink = (event: ChatHostEvent): void => {
      if (!live || !started) return;
      if (event.type === 'state') sendState(event.state);
      else send(event);
    };
    this.hostSinks.add(sink);
    this.watchPage();
    this.updateLive();
    void this.state().then(
      (state) => {
        if (!live) return;
        started = true;
        sendState(state);
        if (this.personal !== null) send({ type: 'personal', state: this.personal.state() });
      },
      () => {},
    );
    return () => {
      live = false;
      this.hostSinks.delete(sink);
      // A pick on the New screen lives in a window: with no window left it goes.
      if (this.hostSinks.size === 0) this.draft.clear();
      this.watchPage();
      this.updateLive();
    };
  }

  /** `ui: 1`: the page draws the generated UI; it gets the trees once the UI feed is built (none after a failed load). */
  watchConversation(id: string, send: ConversationSink, origin: WatchOrigin = 'local', ui?: 1): () => void {
    const pending: PendingAttach = { cancelled: false, detach: null };
    let unwatched = (): void => {};
    const attach = async (): Promise<void> => {
      let conversation: Conversation | null;
      try {
        conversation = await this.resolve(id);
        if (conversation !== null && !conversation.hasBase()) await this.loadBase(conversation);
        if (conversation?.info.mode === 'work') {
          await this.folderState(conversation);
          await this.refreshUserHooks(conversation);
        }
      } catch {
        conversation = null;
      }
      if (pending.cancelled) return;
      if (conversation === null) {
        send({ type: 'gone', seq: 1, reason: 'unknown' });
        return;
      }
      const held = ui === 1 ? await this.uiHold(conversation).catch(() => null) : null;
      if (pending.cancelled) {
        held?.release();
        return;
      }
      const host = this.hosts[conversation.info.mode];
      conversation.info = { ...conversation.info, hot: host.isHot(id) };
      pending.detach = conversation.attach(send, hostView(host, id), held === null ? {} : { ui: 1 });
      held?.release();
      const subject = conversation.info.mode === 'personal' ? PERSONAL_SUBJECT : id;
      unwatched = this.opts.notices?.watched(subject, origin) ?? unwatched;
    };
    void attach();
    return () => {
      pending.cancelled = true;
      pending.detach?.();
      unwatched();
      // A row left open for edit by the last page would keep the queue from sending for good. An edit a paired peer
      // opened held the rows for the peer: when its end lets them go, they are the peer's, as at its own close.
      const conversation = this.conversations.get(id);
      const queue = this.queues.get(id);
      if (conversation !== undefined && queue !== undefined && conversation.listeners === 0) {
        const waited = queue.waiting;
        const peer = queue.peerEditing;
        if (queue.endEdits()) {
          if (peer) this.peerFreed(queue, waited);
          this.queueChanged(conversation, queue);
        }
      }
      if (conversation !== undefined && conversation.listeners === 0) this.hosts.work.unwatchAgents(id);
    };
  }

  /** A live watcher event: while turns run, the endpoint is re-read; the host state follows the engine. */
  onRuntimeEvent(): void {
    for (const mode of CHAT_MODES) void this.hosts[mode].checkEndpoint();
    this.scheduleState();
  }

  /** The local engine serves a new list: pages get it at once, and a model replaced on disk its new size. */
  modelsChanged(): void {
    this.sizes.clear();
    if (this.opts.browser !== undefined) void this.refreshImages();
    this.scheduleState();
  }

  /**
   * Control Panel exit: open requests are answered, every turn is cancelled, then the stop ladder. The agent of Personal
   * stops once `personalEnded`: its run ends first, and the other agents do not wait for that.
   */
  async close(personalEnded: Promise<void> = Promise.resolve()): Promise<void> {
    if (this.closed) return personalEnded;
    this.closed = true;
    if (this.stateTimer !== null) clearTimeout(this.stateTimer);
    this.stateTimer = null;
    if (this.pageGoneTimer !== null) clearTimeout(this.pageGoneTimer);
    this.pageGoneTimer = null;
    this.liveOff?.();
    this.liveOff = null;
    this.draft.clear();
    await Promise.all([
      ...LISTED_MODES.map((mode) => this.hosts[mode].close()),
      personalEnded.then(() => this.hosts.personal.close()),
    ]);
    for (const conversation of this.conversations.values()) conversation.flush();
    this.livePictures.clear();
    this.shotSizes.clear();
    for (const snaps of this.lateForkSnapshots.values()) {
      for (const snap of snaps) {
        if (snap !== null) removeBrowserShotSnapshot(this.opts.paths.browserShots, snap);
      }
    }
    const forked = [...this.lateForkSnapshots.keys()];
    this.lateForkSnapshots.clear();
    this.lateForkUi.clear();
    for (const id of forked) {
      await this.opts.gmail?.forgetConversation(id);
      await this.opts.imessage?.forgetConversation(id);
    }
    await this.isolatedExternalWrite;
    this.remoteControlChats.clear();
    this.isolatedExternalConversations.clear();
    for (const waiter of this.queuedTurnWaiters.values()) waiter({ cancelled: true });
    this.queuedTurnWaiters.clear();
    this.recentQueuedOutcomes.clear();
    this.abortedQueuedRows.clear();
    this.remoteQueuedRows.clear();
    this.hostSinks.clear();
    this.uiPasses.close();
    await Promise.all([...this.uiFeeds.values()].map((feed) => feed.close()));
    await this.uiStore.settled();
    await this.windowsWrite;
    await this.sentModelWrite;
    await this.composerStore.settled();
    await this.contextStore.settled();
  }

  // ── Personal ─────────────────────────────────────────────────────────────────────────────────────────────────────

  /** Once, when the rest of Personal is there. */
  attachPersonal(side: PersonalSide): void {
    this.personal = side;
    this.personalChanged(side.state());
  }

  /** Another live session is read, so its queue and its size are known. */
  personalChanged(state: PersonalState): void {
    const { conversationId } = state;
    if (conversationId !== null && conversationId !== this.threadId) void this.resolve(conversationId).catch(() => {});
    this.threadId = conversationId;
    this.emitHost({ type: 'personal', state });
  }

  /** The model a new chat starts on, as the last host state said; null before the first one. */
  newChatModel(): string | null {
    return this.startModel;
  }

  /**
   * The web rules of Chat, as a session of Personal gets them; null while no provider is set up. The key of one can
   * still wait in 1Password.
   */
  webRules(): string | null {
    const { search, fetch } = this.providers.summary();
    return search === null && fetch === null ? null : this.webSkill;
  }

  /** The accounts that are connected and on for Personal, from memory. */
  personalAccounts(): AccountsOn {
    const { gmail, imessage, github } = this.opts;
    return {
      mail: gmail?.accounts('personal') ?? [],
      messages: imessage?.serves('personal') ?? false,
      github: github?.serves('personal') ?? false,
    };
  }

  /** Why this account is not among {@link personalAccounts}. */
  personalGap(source: AccountSource): SourceGap {
    const { gmail, imessage, github } = this.opts;
    return { mail: gmail, messages: imessage, github }[source]?.gap('personal') ?? 'off';
  }

  /** {@link personalAccounts} is known: each account is read, for a limited time. Never throws. */
  async accountsReady(): Promise<void> {
    const { gmail, imessage, github } = this.opts;
    await Promise.allSettled([gmail?.fresh(), imessage?.fresh(), github?.fresh()]);
  }

  /**
   * What these modes reach of an account changed: only their agents start again when they rest. A change for Personal
   * alone must not end a Work run that waits for the user.
   */
  private servedMoved(modes: readonly ChatMode[]): void {
    for (const mode of modes) if (mode !== 'personal') this.hosts[mode].markStale();
    if (modes.includes('personal')) this.accountsMoved();
    this.scheduleState();
  }

  /** What Personal can read changed: its agent starts again when it rests, and its page shows the new state. */
  private accountsMoved(): void {
    this.hosts.personal.markStale();
    this.tellThread((events) => events.moved(this.threadId ?? ''));
  }

  /** The keys and tokens that this process knows now: no text of the app shows one. */
  knownSecrets(): string[] {
    return needleList(this.needles());
  }

  private tellThread(tell: (events: ThreadEvents) => void): void {
    try {
      if (this.personal !== null) tell(this.personal.events);
    } catch {
      // What Personal makes of an event never changes a turn.
    }
  }

  /** The thread's part of a change that any conversation can have: its turn, its queue. */
  private threadMoved(conversation: Conversation): void {
    if (conversation.info.mode !== 'personal') return;
    this.tellThread((events) => events.moved(conversation.info.id));
    this.threadNotice(conversation);
  }

  /** The notice of an answer of the thread, once nothing of the queue goes on after it. */
  private threadNotice(conversation: Conversation): void {
    const { id } = conversation.info;
    const answer = this.threadAnswer;
    if (answer?.end == null || this.hosts.personal.isBusy(id) || (this.queues.get(id)?.next() ?? null) !== null) return;
    this.threadAnswer = null;
    const { startedAt, end } = answer;
    this.opts.notices?.personal.threadEnded({ end, startedAt, fromPeer: this.hosts.personal.peerLeads(id) });
  }

  /** Personal loads `modelId`: that alone does not make it the model of a new chat, unless a new chat had it before. */
  private personalUses(modelId: string): void {
    if (modelId !== this.sentModel && modelId !== this.startModel) this.personalModels.add(modelId);
  }

  /** The model of a message of the thread: `picked`, or the one Chat starts on once `picked` is gone. Null: no model. */
  private async threadModel(picked: string | null): Promise<string | null> {
    const { models, defaultModelId } = await this.state();
    return models.some((model) => model.id === picked) ? picked : defaultModelId;
  }

  private async threadCreate(input: Parameters<ThreadHost['create']>[0]): Promise<{ conversationId: string }> {
    this.assertOpen();
    if ((await this.endpoint()) === null) throw chatRouteError('inference-stopped');
    const modelId = await this.threadModel(input.modelId);
    if (modelId === null) throw chatRouteError('no-models');
    this.personalUses(modelId);
    const created = this.hosts.personal.createSession({
      modelId,
      addresses: input.addresses,
      ...(input.peer === true ? { unlinkedOnly: true } : {}),
    });
    let session: CreatedSession;
    try {
      session = await this.inCreateBudget(created, () => {
        void created.then((late) => this.removePersonal(late.sessionId)).catch(() => {});
      });
    } catch (error) {
      if (error instanceof AgentHostError) throw chatRouteError(error.code);
      throw error;
    }
    const id = session.sessionId;
    const at = this.now();
    const thinking = this.levelOn(input.thinking, session.modelId);
    if (thinking !== undefined) this.composerStore.setThinking(id, thinking).catch(() => {});
    const conversation = this.newConversation({
      id,
      mode: 'personal',
      title: PERSONAL_TITLE,
      cwd: null,
      modelId: session.modelId,
      createdAt: at,
      updatedAt: at,
      hot: true,
      permissionMode: 'ask',
      ...(thinking === undefined ? {} : { thinking }),
    });
    conversation.marksLoaded = true;
    conversation.seed([], [], null);
    this.conversations.set(id, conversation);
    return { conversationId: id };
  }

  private async threadPrompt(
    id: string,
    input: ThreadPrompt,
    picked: string | null,
    peer: boolean,
  ): Promise<PromptReply> {
    this.assertOpen();
    const conversation = await this.resolve(id);
    if (conversation?.info.mode !== 'personal') throw ApiError.notFound(NO_CONVERSATION);
    const { text, about, attachments = [] } = input;
    if (attachments.some((file) => file.kind === 'file' && looksLikeNowNote(file.text))) {
      throw chatRouteError('attachment-refused');
    }
    const modelId = picked === null ? null : ((await this.threadModel(picked)) ?? picked);
    const thread: ThreadExtras = { pasted: [...input.pasted], about, modelId };
    await this.checkSlash(conversation, text);
    await this.sendChecks(conversation, attachments, false, modelId);
    const host = this.hosts.personal;
    const queued = (): PromptReply =>
      this.enqueue(conversation, text, attachments, undefined, peer, () => ({ thread }));
    if (host.isBusy(id)) return queued();
    try {
      const by = peer ? 'peer' : 'local';
      return {
        turnId: this.startTurn(conversation, text, undefined, attachments, undefined, undefined, by, { thread }).turnId,
      };
    } catch (error) {
      if (host.isBusy(id)) return queued();
      throw error;
    }
  }

  /** The hidden block of a message of the thread, in the tick the message goes to the agent. */
  private nowNote(sessionId: string, prompt: ThreadPrompt): NowNote | null {
    const first = !this.threadStarted.has(sessionId);
    return this.personal?.agent.note({ sessionId, first, prompt }) ?? null;
  }

  private threadContext(id: string): { used: number; window: number } | null {
    const used = this.threadUsed.get(id);
    const conversation = this.conversations.get(id);
    const window = conversation === undefined ? undefined : this.windows.get(conversation.info.modelId);
    return used === undefined || window === undefined ? null : { used, window };
  }

  /** Kept beside the conversation, which drops its transcript while the agent rests and no page shows it. */
  private rememberUse(conversation: Conversation): void {
    const used = conversation.contextUsed();
    if (conversation.info.mode === 'personal' && used !== null) this.threadUsed.set(conversation.info.id, used);
  }

  private threadBusy(id: string): boolean {
    const host = this.hosts.personal;
    return host.isBusy(id) || (this.queues.get(id)?.size ?? 0) > 0 || host.openInteractions(id).length > 0;
  }

  /** A session of the thread as its stream shows it, or any session of Personal from the disk. */
  private async threadEntries(id: string): ReturnType<ThreadHost['entries']> {
    const held = this.conversations.get(id);
    if (held?.info.mode === 'personal' && held.hasBase()) {
      return {
        entries: [...held.shownEntries()],
        turns: [...held.turnMetrics()],
        transcriptError: held.transcriptError(),
      };
    }
    if (this.personalSessionDir(id) === null) throw ApiError.notFound(NO_CONVERSATION);
    const [detail, needles] = await Promise.all([this.readSession(id), this.redactionNeedles()]);
    if (detail === null) throw ApiError.notFound(NO_CONVERSATION);
    return {
      entries: detail.transcript.map((entry) => redactEntry(entry, needles)),
      turns: redactDeep(detail.turns, needles),
      transcriptError: detail.transcriptError ?? null,
    };
  }

  private async threadClose(id: string): Promise<void> {
    if (this.threadBusy(id)) throw chatRouteError('conversation-busy');
    await this.hosts.personal.closeSession(id);
    const conversation = this.conversations.get(id);
    if (conversation?.info.mode === 'personal') await this.goCold(conversation);
  }

  /** Each of `ids`, whatever became of the others; then the first failure. */
  private async personalRemove(ids: readonly string[]): Promise<void> {
    let failed: { error: unknown } | null = null;
    for (const id of ids) {
      try {
        await this.removePersonal(id);
      } catch (error) {
        failed ??= { error };
      }
    }
    await removeChatPromptHistory(personalPaths(this.opts.paths)).catch(() => {});
    if (failed !== null) throw failed.error;
  }

  private async removePersonal(id: string): Promise<void> {
    const host = this.hosts.personal;
    if (host.isBusy(id) || this.deleting.has(id)) throw chatRouteError('conversation-busy');
    this.deleting.add(id);
    try {
      await host.closeSession(id);
      // The agent takes the session out of its search index too; a process is not started for that.
      if (host.launchInfo() !== null && this.personalSessionDir(id) !== null) {
        await host.deleteSession(id, '').catch(() => {});
      }
      for (const left of this.personalFolders(id)) await rm(left, { recursive: true, force: true });
      await this.forgetPersonal(id);
    } finally {
      this.deleting.delete(id);
    }
  }

  /** All the app keeps of a session of Personal beside the agent's files. */
  private async forgetPersonal(id: string): Promise<void> {
    await this.forgetQueue(id);
    await this.contextStore.remove(id).catch(() => {});
    await this.removeSizes(id);
    await this.opts.gmail?.forgetConversation(id);
    await this.opts.imessage?.forgetConversation(id);
    this.conversations.get(id)?.gone('deleted');
    this.conversations.delete(id);
    this.livePictures.keep(id);
    this.threadStarted.delete(id);
    this.threadUsed.delete(id);
  }

  private async personalWipe(): Promise<void> {
    await this.hosts.personal.clear(async () => {
      const ids = scanSessionDirs(this.personalReader.sessionsRoot).dirs;
      for (const { info } of this.conversations.values()) if (info.mode === 'personal') ids.add(info.id);
      for (const id of ids) await this.forgetPersonal(id);
      this.threadAnswer = null;
      for (const dir of personalAgentDirs(this.opts.paths)) await rm(dir, { recursive: true, force: true });
    });
  }

  /**
   * What the agent of Personal says of the thread: no list and no start model hears of it. A background run is no
   * conversation, so its id is not found here.
   */
  private personalListener(): AgentHostListener {
    const conv = (id: string): Conversation | undefined => {
      const c = this.conversations.get(id);
      return c?.info.mode === 'personal' ? c : undefined;
    };
    return {
      onState: () => {
        const models = this.hosts.personal.models();
        this.rememberWindows(models);
        this.rememberLevels(models);
        this.scheduleState();
      },
      onUpdate: (id, line) => conv(id)?.applyLine(line),
      onModel: (id, modelId) => conv(id)?.setInfo({ modelId }),
      onCompaction: (id, compaction, end) => conv(id)?.compactionChanged(compaction, end),
      onNotice: (id, notice) => conv(id)?.notice(notice),
      onNoticeCleared: (id, code) => conv(id)?.clearNotice(code),
      onTurn: (id, turn) => {
        this.updateLive();
        const c = conv(id);
        if (c === undefined || turn === null) return;
        if (this.threadAnswer === null) this.opts.notices?.personal.threadWorks();
        this.threadAnswer = { startedAt: this.threadAnswer?.startedAt ?? turn.startedAt, end: null };
        if (turn.phase === 'running') this.threadSent(c, turn.turnId);
        if (turn.phase === 'running' && !c.info.hot && this.hosts.personal.isHot(id)) c.setInfo({ hot: true });
        c.turnChanged(turn);
      },
      onTurnEnd: (id, result) => {
        const c = conv(id);
        if (c !== undefined) this.threadTurnEnded(c, result);
        this.updateLive();
        this.scheduleState();
        this.busyChanged();
        if (c === undefined) return;
        // After the host's own end steps of this turn: the next row's turn starts from a settled host.
        queueMicrotask(() => {
          if (this.threadAnswer !== null) this.threadAnswer.end = workEndOf(result);
          this.answerEnded(c, result.outcome);
          this.threadMoved(c);
        });
      },
      onCold: (ids) => {
        for (const id of ids) {
          const c = conv(id);
          if (c !== undefined) void this.goCold(c);
        }
      },
    };
  }

  /** The prompt of the turn went to the agent. */
  private threadSent(conversation: Conversation, turnId: string): void {
    const prompt = this.threadPrompts.get(turnId);
    if (prompt === undefined) return;
    const { id } = conversation.info;
    this.threadPrompts.delete(turnId);
    this.threadStarted.add(id);
    this.rowStarted(conversation, turnId, true);
    // The time that the transcript has too. The model can take a while to load before the agent gets the prompt.
    const at = conversation.typedPrompt()?.ts || this.now();
    this.tellThread((events) => events.sent({ conversationId: id, prompt, at }));
  }

  private threadTurnEnded(conversation: Conversation, result: TurnResult): void {
    const { id } = conversation.info;
    const { outcome, turnId } = result;
    this.threadPrompts.delete(turnId);
    this.rowStarted(conversation, turnId, result.unsent !== true);
    if (result.unsent === true) conversation.promptUnsent();
    this.turnCounted(conversation, result);
    this.rememberUse(conversation);
    conversation.turnEnded(result);
    conversation.info = { ...conversation.info, updatedAt: this.now(), hot: this.hosts.personal.isHot(id) };
    this.livePictures.ended(id, turnId);
    if (result.unsent === true || outcome === undefined) return;
    const text = answerText(conversation.shownEntries());
    this.tellThread((events) => events.answered({ conversationId: id, text, outcome, at: this.now() }));
  }

  // ── internals ────────────────────────────────────────────────────────────────────────────────────────────────────

  /**
   * A cold Chat delete goes through the agent when it runs or can start: the session writer refuses a session the
   * agent wrote in the last 30 s (right after a restart or an idle stop), the agent does not.
   */
  private async agentCanStart(host: AgentHost): Promise<boolean> {
    try {
      await host.start();
      return true;
    } catch {
      return false;
    }
  }

  /** The fallback when the agent cannot start: the session writer, whose recent-write refusal is a typed busy. */
  private deleteCold(id: string): void {
    try {
      deleteSession(this.chatReader, id);
    } catch (error) {
      if (error instanceof SessionWriteError && error.kind === 'conflict') throw chatRouteError('conversation-busy');
      throw error;
    }
  }

  /**
   * The stored folder of a Work conversation against the folder rule; a problem is kept on the conversation (the page
   * shows why it cannot continue) and returned. The folder can go away between turns; nothing here throws.
   */
  private async folderState(conversation: Conversation): Promise<CwdProblem | null> {
    const stored = conversation.info.cwd;
    const check = stored === null ? null : await checkWorkFolder(stored, this.folderRules);
    const problem: CwdProblem | null = check === null ? 'missing' : check.ok ? null : check.problem;
    if ((conversation.info.cwdProblem ?? null) !== problem) {
      const info = { ...conversation.info };
      delete info.cwdProblem;
      conversation.info = info;
      conversation.setInfo(problem === null ? {} : { cwdProblem: problem });
    }
    return problem;
  }

  /**
   * One change of `conversations.json`, after every earlier one. Ids with no session in the Work agent home are
   * dropped, except `keep` (a session the agent made a moment ago) and the conversations this service holds.
   */
  private indexWrite(change: (index: WorkIndex) => void, keep?: string): Promise<void> {
    const run = async (): Promise<void> => {
      await mkdir(this.opts.paths.root, { recursive: true, mode: 0o700 });
      const index = readWorkIndexSync(this.opts.paths.conversations);
      change(index);
      const onDisk = this.workReader.scan().sessions;
      index.work = index.work.filter((e) => e.id === keep || onDisk.has(e.id) || this.conversations.has(e.id));
      await writeWorkIndex(this.opts.paths.conversations, index);
    };
    const next = this.indexChain.then(run, run);
    this.indexChain = next.catch(() => {});
    return next;
  }

  /** The forks this service holds of conversation `id` name its new title, or (null) that it was deleted. */
  private originChanged(id: string, title: string | null): void {
    for (const c of this.conversations.values()) {
      if (c.info.forkOf?.id === id) c.setInfo({ forkOf: { id, title } });
    }
  }

  /** What {@link ChatServiceOptions.canReachPerson} says changed. */
  reachChanged(): void {
    this.watchPage();
  }

  /** Nobody is left to answer an open request: no window holds the host stream, and nothing else reaches the person. */
  private nobodyAnswers(): boolean {
    return this.hostSinks.size === 0 && this.opts.canReachPerson?.() !== true;
  }

  /** Open requests while {@link nobodyAnswers}: denied once {@link PAGE_GONE_MS} passed. */
  private watchPage(): void {
    const open = this.hosts.work.hasOpenInteractions() || this.hosts.chat.hasOpenInteractions();
    const waiting = !this.closed && open && this.nobodyAnswers();
    if (!waiting) {
      if (this.pageGoneTimer !== null) clearTimeout(this.pageGoneTimer);
      this.pageGoneTimer = null;
      return;
    }
    if (this.pageGoneTimer !== null) return;
    this.pageGoneTimer = setTimeout(() => {
      this.pageGoneTimer = null;
      if (this.nobodyAnswers()) {
        this.hosts.work.denyOpen();
        this.hosts.chat.denyOpen();
      }
    }, this.opts.pageGoneMs ?? PAGE_GONE_MS);
    this.pageGoneTimer.unref?.();
  }

  /** The generated UI engine, loaded on first need; null with no loader or after a failed load (logged once). */
  private genui(): Promise<GenuiModule | null> {
    if (this.genuiLoad === null) {
      const load = this.opts.genui;
      this.genuiLoad =
        load === undefined
          ? Promise.resolve(null)
          : load().then(
              (mod) => (typeof mod.UiDocs === 'function' ? mod : null),
              (error: unknown) => {
                uiLog(`the engine did not load, so views draw as code: ${errorText(error)}`);
                return null;
              },
            );
    }
    return this.genuiLoad;
  }

  /**
   * The conversation's UI feed, built on first need; null when the engine is off or the conversation is gone. The
   * thread of Personal never gets one, whoever asks: a view's button sends its text as words of the user, and there
   * those allow a note or a job. So it has no tree, no pass and no ui-state file (docs/personal-agent.md).
   */
  private uiReady(conversation: Conversation): Promise<ConversationUiFeed | null> {
    const { id, mode } = conversation.info;
    if (mode === 'personal') return Promise.resolve(null);
    const live = this.uiFeeds.get(id);
    if (live !== undefined && !live.closed) return Promise.resolve(live);
    let building = this.uiBuilding.get(id);
    if (building === undefined) {
      building = this.buildUiFeed(conversation)
        .catch((error: unknown) => {
          uiLog(`the views of conversation ${id} did not open: ${errorText(error)}`);
          return null;
        })
        .finally(() => this.uiBuilding.delete(id));
      this.uiBuilding.set(id, building);
    }
    return building;
  }

  private async buildUiFeed(conversation: Conversation): Promise<ConversationUiFeed | null> {
    const mod = await this.genui();
    if (mod === null || this.closed) return null;
    const id = conversation.info.id;
    if (!conversation.hasBase()) await this.loadBase(conversation);
    const read = await this.uiStore.read(id);
    if (this.closed || this.conversations.get(id) !== conversation) return null;
    const needles = needleList(this.needles());
    for (const record of Object.values(read.records)) {
      if (record.pass !== undefined) record.pass = { ...record.pass, text: redactText(record.pass.text, needles) };
    }
    let docs: UiDocs;
    let writable = read.writable;
    try {
      docs = new mod.UiDocs({ v: 1, fences: { ...read.records } });
    } catch {
      uiLog(`ui state of conversation ${id} was refused; its views keep their first values`);
      docs = new mod.UiDocs(null);
      writable = false;
    }
    const feed: ConversationUiFeed = new ConversationUiFeed({
      docs,
      view: () => conversation.shownEntries(),
      records: read.records,
      writable,
      save: (records) => this.uiStore.write(id, records),
      onAsks: (asks) => this.uiAsks(conversation, feed, asks),
      log: uiLog,
      onClosed: () => {
        if (this.uiFeeds.get(id) === feed) this.uiFeeds.delete(id);
      },
    });
    if (!conversation.setUiFeed(feed)) {
      void feed.close();
      return null;
    }
    this.uiFeeds.set(id, feed);
    return feed;
  }

  /** The conversation's UI feed, kept open until `release`; null when the UI is off. */
  private async uiHold(conversation: Conversation): Promise<{ feed: ConversationUiFeed; release: () => void } | null> {
    for (let tries = 0; tries < 3; tries++) {
      const feed = await this.uiReady(conversation);
      if (feed === null) return null;
      if (!feed.closed && conversation.uiOn) return { feed, release: conversation.holdUi() };
    }
    return null;
  }

  private async passHold(id: string): Promise<PassHold | null> {
    const conversation = this.conversations.get(id);
    if (conversation === undefined) return null;
    const held = await this.uiHold(conversation);
    if (held === null) return null;
    return { feed: held.feed, publish: (ops) => conversation.uiOps(ops), release: held.release };
  }

  /** A pass waits while its conversation runs a turn or a rewind. */
  private uiPassWaits(id: string): boolean {
    const conversation = this.conversations.get(id);
    if (conversation === undefined) return false;
    return this.hosts[conversation.info.mode].isBusy(id) || this.rewinding.has(id);
  }

  /**
   * Markers that settled with no pass result: a stored result is drawn again; a marker of the newest answer gets its
   * pass; an older one is marked failed (Try again runs it).
   */
  private uiAsks(conversation: Conversation, feed: ConversationUiFeed, asks: readonly UiPassAsk[]): void {
    if (feed.closed) return;
    const id = conversation.info.id;
    const newest = lastTypedIndex(conversation.shownEntries());
    const ops: UiOp[] = [];
    for (const ask of asks) {
      const ref: UiFenceRef = { entry: ask.entry, ordinal: ask.ordinal, key: ask.key };
      const stored = feed.storedPass(ask.key);
      if (stored !== null) {
        if (stored.text !== '') ops.push(...feed.pass(ref, stored.text, true, true));
        if (stored.status === 'failed') ops.push(...feed.passFailed(ref, 'failed'));
      } else if (ask.entry > newest) {
        this.uiPasses.enqueue(id, ref);
      } else {
        ops.push(...feed.passFailed(ref, 'not run'));
      }
    }
    conversation.uiOps(ops);
  }

  /** A fork: the source's view state of the entries its copy keeps. Never rejects. */
  private async uiKept(from: string, before: number): Promise<UiRecords> {
    try {
      const live = this.uiFeeds.get(from);
      if (live !== undefined) await live.flush();
      return await this.uiStore.kept(from, before);
    } catch {
      uiLog(`ui state of conversation ${from} was not copied`);
      return noUiRecords();
    }
  }

  /** A fork: the copy gets the view state {@link uiKept} read. Never rejects. */
  private async uiCopy(to: string, kept: Promise<UiRecords>): Promise<void> {
    const records = await kept;
    if (Object.keys(records).length === 0) return;
    await this.uiStore.write(to, records).catch(() => uiLog(`ui state of conversation ${to} was not written`));
  }

  /** The conversation is deleted: its passes and its view state go. */
  private uiForget(id: string): void {
    this.uiPasses.forget(id);
    this.uiFeeds.delete(id);
    void this.uiStore.remove(id).catch(() => {});
  }

  private assertOpen(): void {
    if (this.closed) throw chatRouteError('agent-crashed');
  }

  private async assertChatReady(): Promise<void> {
    if (!this.chatSkillOk || !(await this.ensureSkills())) throw chatRouteError('skill-bundle-corrupt');
  }

  /** The start-up skill sync ran; true when the Chat skill is installed and verified. */
  private ensureSkills(): Promise<boolean> {
    return this.providers.chatSkillReady().catch(() => false);
  }

  private async endpoint(): Promise<InferenceEndpoint | null> {
    const endpoint = await this.readEndpoint();
    if (endpoint !== null) this.inferenceToken = endpoint.token;
    return endpoint;
  }

  /** A transcript read from disk may hold the inference token or a provider key: both are known before the seed. */
  private async loadNeedles(): Promise<void> {
    await Promise.all([this.endpoint(), this.providers.settled().catch(() => {})]);
  }

  private needles(): string[] {
    const needles = [
      ...this.providers.secretNeedles(),
      ...(this.opts.gmail?.secretNeedles() ?? []),
      ...(this.opts.imessage?.secretNeedles() ?? []),
      ...(this.opts.github?.secretNeedles() ?? []),
      ...(this.opts.browser?.secretNeedles() ?? []),
      ...(this.opts.logins?.secretNeedles() ?? []),
      ...(this.personal?.agent.secretNeedles() ?? []),
    ];
    if (this.inferenceToken !== null) needles.push(this.inferenceToken);
    return needles;
  }

  private newConversation(info: ConversationInfo): Conversation {
    return new Conversation(info, {
      needles: () => this.needles(),
      flushMs: this.opts.flushMs,
      noFolder: (cwd) => this.isScratchFolder(cwd),
      shotBytes: (callId) =>
        this.shotSizes.get(info.id)?.get(callId) ?? statBrowserShot(this.opts.paths.browserShots, info.id, callId),
    });
  }

  /**
   * A conversation of Chat or Work this service knows: in its table, or a session on disk. A session of Personal, a
   * background run too, is 409 `personal-session`: only {@link streamed} takes the thread.
   */
  private async known(id: string): Promise<Conversation> {
    const conversation = await this.resolve(id);
    if (conversation?.info.mode === 'personal' || (conversation === null && this.personalSessionDir(id) !== null)) {
      throw personalSessionError();
    }
    if (conversation === null) throw ApiError.notFound(NO_CONVERSATION);
    return conversation;
  }

  /** What the conversation stream shows can be stopped, answered and queued to: {@link known}, or the thread. */
  private async streamed(id: string): Promise<Conversation> {
    const conversation = await this.resolve(id);
    if (conversation === null) throw ApiError.notFound(NO_CONVERSATION);
    return conversation;
  }

  private resolve(id: string): Promise<Conversation | null> {
    const known = this.conversations.get(id);
    if (known !== undefined) return Promise.resolve(known);
    let pending = this.resolving.get(id);
    if (pending === undefined) {
      pending = this.readConversation(id).finally(() => this.resolving.delete(id));
      this.resolving.set(id, pending);
    }
    return pending;
  }

  /** A session's detail, from the agent home it is in. */
  private async readSession(id: string): Promise<SessionDetailResponse | null> {
    if (this.conversations.get(id)?.info.mode !== 'personal' && this.personalSessionDir(id) === null) {
      return this.opts.readSession(id);
    }
    const detail = await (this.opts.readPersonalSession?.(id) ?? this.personalReader.detail(id));
    if (detail === null) return null;
    const transcript: TranscriptEntry[] = [];
    for (const entry of detail.transcript) {
      if (entry.kind !== 'user') transcript.push(entry);
      // A note is what the app told the model about a refused call: the agent keeps it as words of the user.
      else if (entry.note !== true) transcript.push({ ...entry, text: withFileMarks(entry.text) });
    }
    return { ...detail, transcript };
  }

  private async readConversation(id: string): Promise<Conversation | null> {
    const [detail, , record] = await Promise.all([
      this.readSession(id),
      this.loadNeedles(),
      this.contextStore.read(id),
    ]);
    if (detail === null) return null;
    const origin = detail.session.origin;
    if (origin === 'agent') return null;
    // A background run is no conversation: the run page reads it with `ThreadHost.entries`.
    if (origin === 'personal' && detail.session.kind === 'headless') return null;
    const existing = this.conversations.get(id);
    if (existing !== undefined) return existing;
    const conversation = this.newConversation(infoOf(detail, origin, this.hosts[origin].isHot(id)));
    this.seedFromDisk(conversation, detail, record);
    await this.loadMarks(conversation);
    await this.loadQueue(conversation);
    const raced = this.conversations.get(id);
    if (raced !== undefined) return raced;
    this.conversations.set(id, conversation);
    return conversation;
  }

  private async loadBase(conversation: Conversation): Promise<void> {
    const id = conversation.info.id;
    const [detail, , record] = await Promise.all([
      this.readSession(id),
      this.loadNeedles(),
      this.contextStore.read(id),
    ]);
    if (conversation.hasBase()) return;
    if (detail === null) {
      conversation.seed([], [], null);
      return;
    }
    const title = conversation.info.mode === 'personal' ? '' : agentTitle(detail.session.title);
    conversation.info = { ...conversation.info, title: title || conversation.info.title };
    this.seedFromDisk(conversation, detail, record);
  }

  /**
   * The transcript and count on disk. The count the newest stored turn end carries is measured while it holds
   * (`endCount`); a session written before mlx-agent v0.3.9 has none, and then the context record's count wins while
   * the record holds. Else the last stored count, an estimate.
   */
  private seedFromDisk(conversation: Conversation, detail: SessionDetailResponse, record: ContextRecord | null): void {
    const { id, mode, modelId } = conversation.info;
    // An agent that crashed on the first message can have stored none of it.
    if (mode === 'personal') {
      if (detail.transcript.some((entry) => entry.kind === 'user')) this.threadStarted.add(id);
      else this.threadStarted.delete(id);
    }
    const ended = endCount(detail.endUsed ?? null, detail.transcript, detail.turns, modelId);
    const holds = record !== null && recordMatches(record, detail.transcript, detail.turns, modelId);
    const used = ended ?? (holds ? record.used : (detail.contextUsed ?? null));
    conversation.seed(detail.transcript, detail.turns, detail.transcriptError ?? null, used, ended !== null || holds);
    this.rememberUse(conversation);
  }

  // ── the queue ────────────────────────────────────────────────────────────────────────────────────────────────────

  /** The conversation's queue, made empty on first use. */
  private queueOf(id: string): ConversationQueue {
    let queue = this.queues.get(id);
    if (queue === undefined) {
      queue = new ConversationQueue();
      this.queues.set(id, queue);
    }
    return queue;
  }

  /**
   * The rows a conversation left queued in an earlier app run, held: nothing typed then is sent without the user. The
   * file's thinking level becomes the conversation's.
   */
  private async loadQueue(conversation: Conversation): Promise<void> {
    const id = conversation.info.id;
    const record = await this.composerStore.read(id);
    if (!this.queues.has(id) && record.queue.length > 0) {
      this.queues.set(id, new ConversationQueue(record.queue, { why: 'restart' }));
    }
    if (record.thinking !== undefined) conversation.info = { ...conversation.info, thinking: record.thinking };
    if (record.perfMetrics === true) conversation.info = { ...conversation.info, perfMetrics: true };
    const queue = this.queues.get(id);
    if (queue !== undefined) conversation.queueChanged(queue.view());
  }

  /** A deleted conversation's queue and its composer file go with it. */
  private async forgetQueue(id: string): Promise<void> {
    const queue = this.queues.get(id);
    if (queue !== undefined) {
      for (const row of queue.stored()) {
        this.abortedQueuedRows.delete(row.id);
        this.remoteQueuedRows.delete(row.id);
        this.notifyQueuedRow(row.id, { cancelled: true });
      }
    }
    this.queues.delete(id);
    await this.composerStore.remove(id).catch(() => {});
  }

  private notifyQueuedRow(rowId: string, outcome: { turnId: string } | { cancelled: true }): void {
    const waiter = this.queuedTurnWaiters.get(rowId);
    if (waiter !== undefined) {
      this.queuedTurnWaiters.delete(rowId);
      waiter(outcome);
      return;
    }
    this.recentQueuedOutcomes.delete(rowId);
    this.recentQueuedOutcomes.set(rowId, outcome);
    while (this.recentQueuedOutcomes.size > RECENT_QUEUED_OUTCOMES_MAX) {
      const oldest = this.recentQueuedOutcomes.keys().next().value;
      if (oldest === undefined) break;
      this.recentQueuedOutcomes.delete(oldest);
    }
  }

  private removeQueuedRowForAbort(id: string, rowId: string): void {
    const queue = this.queues.get(id);
    if (queue === undefined) return;
    const row = queue.row(rowId);
    if (row === undefined || !queue.remove(rowId)) return;
    this.abortedQueuedRows.delete(rowId);
    this.remoteQueuedRows.delete(rowId);
    const conversation = this.conversations.get(id);
    if (conversation !== undefined) {
      this.publishQueue(conversation, queue, true);
      void this.dropQueuedPdfs(conversation, queue, [row]).catch(() => {});
    } else {
      this.composerStore.write(id, { queue: queue.stored() }).catch(() => {});
    }
    this.notifyQueuedRow(rowId, { cancelled: true });
  }

  private enqueue(
    conversation: Conversation,
    text: string,
    attachments: readonly AttachmentInput[],
    plan: boolean | undefined,
    unlinkedOnly: boolean,
    extras: () => MessageExtras = () => ({}),
  ): { queued: string } {
    const id = conversation.info.id;
    if (this.deleting.has(id)) throw chatRouteError('conversation-busy');
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    const queue = this.queueOf(id);
    if (queue.full) throw new ApiError('E_CONFLICT', QUEUE_FULL_MESSAGE, 'queue-full');
    const row = queue.add({
      text,
      attachments: [...attachments],
      ...(plan === undefined ? {} : { plan }),
      queuedAt: this.now(),
      ...(this.hosts[conversation.info.mode].opOf(id) === null && !this.rewinding.has(id)
        ? {}
        : { unheld: true as const }),
      ...(unlinkedOnly ? { unlinkedOnly: true as const } : {}),
      ...extras(),
    });
    if (row === null) throw new ApiError('E_CONFLICT', QUEUE_FULL_MESSAGE, 'queue-full');
    this.publishQueue(conversation, queue, true);
    return { queued: row.id };
  }

  /**
   * ⌘Enter while busy: the text goes to the running answer. Null when no prompt took it and the conversation is idle
   * now (the caller starts a new answer); a refused or late one while busy joins the queue. A steer needs no place in
   * the list: with the list full, a late reply is waited for, and a refusal while busy is 409 `steer-busy`.
   */
  private async steerText(
    conversation: Conversation,
    text: string,
    plan: boolean | undefined,
    unlinkedOnly: boolean,
  ): Promise<PromptReply | null> {
    const id = conversation.info.id;
    const outcome = await this.hosts.work.steer(id, text, unlinkedOnly);
    if (outcome === 'sent') return this.steerTaken(conversation, text);
    if (outcome === 'not-now') return this.steerRefused(conversation, text, plan, unlinkedOnly);
    if (this.queues.get(id)?.full === true) {
      return (await outcome.late)
        ? this.steerTaken(conversation, text)
        : this.steerRefused(conversation, text, plan, unlinkedOnly);
    }
    const queued = this.enqueue(conversation, text, [], plan, unlinkedOnly);
    const queue = this.queueOf(id);
    queue.setSteering(queued.queued, true);
    this.lateSteer(conversation, queue, queued.queued, text, outcome.late);
    return { ...queued, steer: 'late' };
  }

  private steerTaken(conversation: Conversation, text: string): PromptReply {
    if (this.conversations.get(conversation.info.id) === conversation) conversation.steerSent(text);
    return { steered: true };
  }

  /** ⌘Enter text no prompt took: null when no answer runs (a new one starts), else it joins the queue. */
  private steerRefused(
    conversation: Conversation,
    text: string,
    plan: boolean | undefined,
    unlinkedOnly: boolean,
  ): PromptReply | null {
    const id = conversation.info.id;
    if (!this.hosts.work.isBusy(id) && !this.rewinding.has(id)) return null;
    if (this.queues.get(id)?.full === true) throw ApiError.conflict(STEER_BUSY, 'steer-busy');
    return { ...this.enqueue(conversation, text, [], plan, unlinkedOnly), steer: 'refused' };
  }

  /** The agent took a row's Send now: its text shows in the answer and the row leaves. */
  private steered(conversation: Conversation, queue: ConversationQueue, rowId: string, text: string): void {
    const id = conversation.info.id;
    if (this.conversations.get(id) !== conversation) return;
    conversation.steerSent(text);
    if (this.queues.get(id) === queue) {
      // A row edited while the reply was late holds words the agent never got: it stays as a message of its own.
      if (queue.row(rowId)?.text === text) {
        queue.remove(rowId);
        this.abortedQueuedRows.delete(rowId);
        this.remoteQueuedRows.delete(rowId);
        this.notifyQueuedRow(rowId, { cancelled: true });
        this.publishQueue(conversation, queue, true);
      } else {
        queue.setSteering(rowId, false);
      }
    }
    void this.drainQueue(id, false);
  }

  /** A Send now with no reply in time: the row waits for it; a late yes moves it into the answer, a no frees it. */
  private lateSteer(
    conversation: Conversation,
    queue: ConversationQueue,
    rowId: string,
    text: string,
    late: Promise<boolean>,
  ): void {
    void late.then((took) => {
      if (took) {
        this.steered(conversation, queue, rowId, text);
        return;
      }
      if (queue.setSteering(rowId, false)) void this.drainQueue(conversation.info.id, false);
    });
  }

  /** The page gets the new view; `store`: the rows changed, so the composer file is written again. */
  private publishQueue(conversation: Conversation, queue: ConversationQueue, store: boolean): void {
    conversation.queueChanged(queue.view());
    this.opts.notices?.changed(conversation.info.id);
    this.threadMoved(conversation);
    if (store) {
      const id = conversation.info.id;
      // The rows stay in memory when the write fails: only a restart would lose them.
      this.composerStore.write(id, { queue: queue.stored() }).catch(() => {});
    }
  }

  /**
   * A paired peer's change ended the last edit or Send now the rows `waited` for (or the last page leaving ended an
   * edit a peer opened): it lets them go, as its Send next does, so every row queued now is the peer's, however late
   * each one goes.
   */
  private peerFreed(queue: ConversationQueue, waited: boolean): void {
    if (waited && !queue.waiting) queue.peerReleased();
  }

  /** A route changed the rows or an edit: published, stored, and the next row goes if it is due. */
  private queueChanged(conversation: Conversation, queue: ConversationQueue): void {
    this.publishQueue(conversation, queue, true);
    void this.drainQueue(conversation.info.id, false);
  }

  private holdQueue(conversation: Conversation, hold: QueueHold): void {
    const queue = this.queues.get(conversation.info.id);
    if (queue !== undefined && queue.holdFor(hold)) this.publishQueue(conversation, queue, false);
  }

  /**
   * A rewind ended. Done or partial: the thread is cut before the plan's entry (not for files only), Chat's address
   * ledger follows the kept entries, Work stores the rule; then the page hears the end (a partial one names the files
   * not put back), and the context is read again. The queue sends its next row after a done rewind whose browser close
   * succeeded and holds after any other end.
   */
  private async rewindEnded(
    conversation: Conversation,
    plan: RewindHeld,
    mode: RewindMode,
    end: RewindHostEnd,
    beforeShotFiles: ReadonlySet<string> | null,
    beforeShotCalls: ReadonlySet<string> | null,
  ) {
    const id = conversation.info.id;
    const host = this.hosts[conversation.info.mode];
    const shouldHold = end.outcome !== 'done' || end.browserCloseFailed === true;
    try {
      this.updateLive();
      this.scheduleState();
      this.busyChanged();
      if (shouldHold) this.answerEnded(conversation, 'failed');
      if (end.outcome !== 'done' && end.outcome !== 'partial') {
        conversation.rewound({
          outcome: end.outcome === 'failed' && end.failure === 'load-slow' ? 'load-slow' : end.outcome,
        });
        return;
      }
      if (mode !== 'files') {
        const kept = conversation.cut(plan.entry, hostView(host, id));
        if (!conversation.uiOn) void this.uiStore.cut(id, plan.entry).catch(() => {});
        const queue = this.queues.get(id);
        if (queue?.cutUiNotes(plan.entry) === true) this.publishQueue(conversation, queue, true);
        host.rebuildLedger(id, kept);
        this.keepLivePictures(conversation);
        await this.pruneShots(conversation.info.mode, id, beforeShotFiles, beforeShotCalls).catch(() => {});
      }
      if (conversation.info.mode === 'work') {
        const line: PermissionLine = {
          kind: 'rewind',
          at: this.now(),
          mode,
          files: end.restored,
          ...(mode === 'files' ? {} : { from: plan.from }),
        };
        conversation.permissionMark(markOf(line, this.settingsPlace(conversation)));
        await this.permissionLog.append(id, line).catch(() => {});
      }
      // Hold any rows queued while cleanup awaited before announcing rewind end.
      if (shouldHold) this.answerEnded(conversation, 'failed');
      const browserClose = end.browserCloseFailed === true ? { browserCloseFailed: true as const } : {};
      if (end.outcome === 'done') {
        conversation.rewound({ outcome: 'done', mode, restored: end.restored, entry: plan.entry, ...browserClose });
      } else {
        const needles = needleList(this.needles());
        const failed = planFiles(
          end.failed.map((path) => ({ path, state: 'clean' as const })),
          (path) => visibleText(redactText(path, needles)),
        );
        conversation.rewound({
          outcome: 'partial',
          mode,
          restored: end.restored,
          entry: plan.entry,
          failed: failed.files.map((file) => file.path),
          failedMore: failed.filesMore,
          ...browserClose,
        });
      }
      conversation.info = { ...conversation.info, updatedAt: this.now() };
      this.emitHost({ type: 'conversations-changed' });
    } finally {
      this.rewinding.delete(id);
      if (shouldHold) this.answerEnded(conversation, 'failed');
    }
    const info = await host.contextInfo(id);
    if (info?.used != null && !host.isBusy(id)) conversation.contextRead(info.used);
    if (!shouldHold) this.answerEnded(conversation, 'completed');
  }

  /** An answer, a wake or a manual compaction ended: a completed one sends the next row, any other holds the list. */
  private answerEnded(
    conversation: Conversation,
    outcome: TurnOutcome | 'compacted' | 'stopped' | 'failed' | 'load-slow' | undefined,
  ): void {
    this.opts.notices?.changed(conversation.info.id);
    this.uiPasses.kick();
    const queue = this.queues.get(conversation.info.id);
    if (queue === undefined || queue.size === 0) return;
    if (outcome === 'completed' || outcome === 'compacted') void this.drainQueue(conversation.info.id, false);
    else this.holdQueue(conversation, { why: outcome === 'cancelled' || outcome === 'stopped' ? 'stopped' : 'failed' });
  }

  /**
   * Sends the queue's next row through the checks of a typed message, when the conversation is free: no turn, wake,
   * history op or recap, no wake due, no row open for edit, not held. A failed check holds the list with its sentence
   * and the row stays. `user` (Send next): a due wake and the engine-lost wall do not hold it back, as for a
   * message the user types. A conversation busy again by the time the checks end keeps the row for that answer's end.
   * A drain asked for while one checks its row runs once that check ended. The row stays in the queue, out of the list,
   * until its prompt went to the agent. A row a paired peer typed, gave its words or let go is the peer's turn; any
   * other row follows the session's lead as it is when the row starts.
   */
  private async drainQueue(id: string, user: boolean): Promise<void> {
    if (this.closed) return;
    const asked = this.draining.get(id);
    if (asked !== undefined) {
      asked.again = true;
      asked.user ||= user;
      return;
    }
    const conversation = this.conversations.get(id);
    const queue = this.queues.get(id);
    if (conversation === undefined || queue === undefined) return;
    const host = this.hosts[conversation.info.mode];
    const free = (): boolean =>
      !this.closed &&
      !host.isBusy(id) &&
      !this.rewinding.has(id) &&
      !this.isForkSourceHeld(id) &&
      host.recapState(id) === null &&
      !this.deleting.has(id) &&
      (user || (!host.wakeDue(id) && !host.goalRuns(id)));
    const row = queue.next();
    if (row === null || !free()) return;
    if (!user && conversation.info.mode === 'work' && host.engineLostTasks()) {
      this.holdQueue(conversation, blockedHold(chatRouteError('engine-lost')));
      return;
    }
    const checking = { again: false, user: false };
    this.draining.set(id, checking);
    let cwd: string | undefined;
    try {
      cwd = await this.sendChecks(conversation, row.attachments, false, row.thread?.modelId);
    } catch (error) {
      if (queue.next() === row) this.holdQueue(conversation, blockedHold(error));
      return;
    } finally {
      this.draining.delete(id);
      if (checking.again) queueMicrotask(() => void this.drainQueue(id, checking.user));
    }
    if (queue.next() !== row || !free() || this.conversations.get(id) !== conversation) return;
    let started: { turnId: string };
    try {
      started = this.startTurn(
        conversation,
        row.text,
        cwd,
        row.attachments,
        row.plan,
        undefined,
        row.unlinkedOnly === true ? 'peer' : 'follow',
        row,
      );
    } catch (error) {
      if (!host.isBusy(id)) this.holdQueue(conversation, blockedHold(error));
      return;
    }
    queue.sending(row.id, started.turnId);
    this.notifyQueuedRow(row.id, { turnId: started.turnId });
    this.publishQueue(conversation, queue, false);
  }

  /** The message of the turn left for the agent (`sent`), or it never did and changes no start model. */
  private modelSent(turnId: string, sent: boolean): void {
    const model = this.sendingModels.get(turnId);
    if (model === undefined) return;
    this.sendingModels.delete(turnId);
    if (sent) this.sentAt = this.now();
    if (sent) this.personalModels.delete(model);
    if (sent && model !== this.sentModel) {
      this.sentModel = model;
      this.sentModelWrite = this.sentModelWrite
        .then(() => writeLastModel(this.opts.paths.lastModel, model))
        .catch(() => {});
    }
    this.scheduleState();
  }

  /** The turn of the row being sent: its prompt went to the agent (`sent`) and the row leaves, or it never did. */
  private rowStarted(conversation: Conversation, turnId: string, sent: boolean): void {
    const queue = this.queues.get(conversation.info.id);
    if (queue === undefined) return;
    const rowId = queue.startingRowId(turnId);
    if (sent) {
      if (rowId !== null) {
        this.abortedQueuedRows.delete(rowId);
        this.remoteQueuedRows.delete(rowId);
      }
      if (queue.sent(turnId)) this.publishQueue(conversation, queue, true);
      return;
    }
    if (queue.notSent(turnId)) {
      const wasAborted = rowId !== null && this.abortedQueuedRows.delete(rowId);
      const wasRemote = rowId !== null && this.remoteQueuedRows.delete(rowId);
      if (rowId !== null && (wasAborted || wasRemote)) {
        this.removeQueuedRowForAbort(conversation.info.id, rowId);
        return;
      }
      this.publishQueue(conversation, queue, false);
    }
  }

  private startTurn(
    conversation: Conversation,
    text: string,
    cwd?: string,
    attachments: readonly AttachmentInput[] = [],
    plan?: boolean,
    sendable?: () => boolean,
    by: TurnBy = 'local',
    extras: MessageExtras = {},
  ): { turnId: string } {
    const { id, mode } = conversation.info;
    const { thread, uiNote } = extras;
    const host = this.hosts[mode];
    const modelId = thread?.modelId ?? conversation.info.modelId;
    const picked = conversation.info.thinking;
    const thinking = thread === undefined ? picked : this.levelOn(picked, modelId);
    // Read in the tick the turn starts: a peer's say during the follow-up's own checks counts.
    const unlinkedOnly = by === 'peer' || (by === 'follow' && host.peerLeads(id));
    if (host.isBusy(id) || this.deleting.has(id) || this.rewinding.has(id)) throw chatRouteError('conversation-busy');
    // A delete that finished while the prompt read the disk: the agent would load the deleted session back.
    if (this.conversations.get(id) !== conversation) throw ApiError.notFound('No such conversation.');
    const entries = conversation.diskEntries();
    const prompt: ThreadPrompt | null =
      thread === undefined ? null : { text, pasted: thread.pasted, attachments: [...attachments], about: thread.about };
    const isolatedExternal = this.isolatedExternalConversations.has(id);
    let started;
    try {
      started = host.startTurn(
        id,
        text,
        {
          modelId,
          ...(cwd === undefined ? {} : { cwd }),
          ...(entries === undefined ? {} : { entries }),
          ...(thinking === undefined ? {} : { thinking }),
          ...(unlinkedOnly ? { unlinkedOnly: true } : {}),
          ...(isolatedExternal ? { isolatedExternal: true } : {}),
        },
        attachments,
        {
          plan: plan === true,
          ...(sendable === undefined ? {} : { sendable }),
          ...(prompt === null ? {} : { nowNote: () => this.nowNote(id, prompt), typed: typedOf(prompt) }),
          ...(uiNote === undefined ? {} : { uiNote }),
        },
      );
    } catch (error) {
      if (error instanceof AgentHostError) throw chatRouteError(error.code);
      throw error;
    }
    if (prompt === null) this.sendingModels.set(started.turnId, modelId);
    else {
      this.threadPrompts.set(started.turnId, prompt);
      this.personalUses(modelId);
    }
    if (modelId !== conversation.info.modelId) {
      conversation.modelSwitch(modelId);
      conversation.setInfo({ modelId, ...(thinking === undefined ? {} : { thinking }) });
    }
    this.scheduleState();
    conversation.clearNotice('no-plan-mode');
    conversation.clearNotice('question-too-long');
    const before = plan === true ? conversation.modeState() : null;
    if (before !== null && before.mode !== 'plan') {
      this.planAsked.set(id, { turnId: started.turnId, moves: before.moves });
    } else {
      this.planAsked.delete(id);
    }
    const picturesRef = conversation.hasBase() ? this.livePictures.add(id, started.turnId, attachments) : null;
    conversation.userPrompt(text, sentViews(attachments), picturesRef ?? undefined);
    void started.done.catch(() => {});
    this.threadMoved(conversation);
    const toolPdf = conversation.info.mode === 'work' ? attachments.find(isToolPdf) : undefined;
    if (toolPdf !== undefined) {
      this.hostStart(conversation, started, pdfToolId(toolPdf.stage, toolPdf.pages));
    }
    this.updateLive();
    this.busyChanged();
    return { turnId: started.turnId };
  }

  private listenerFor(mode: ListedMode): AgentHostListener {
    const conv = (id: string): Conversation | undefined => {
      const c = this.conversations.get(id);
      return c?.info.mode === mode ? c : undefined;
    };
    const { notices } = this.opts;
    return {
      onState: () => {
        this.rememberWindows(this.hosts[mode].models());
        this.rememberLevels(this.hosts[mode].models());
        this.scheduleState();
        // Every helper, history op and due wake that ends comes with a state.
        notices?.somethingChanged();
      },
      onUpdate: (id, line) => {
        const c = conv(id);
        if (c !== undefined) c.applyLine(line);
        else if (this.creates > 0) this.keepEarly(id, line);
        if (c !== undefined && line.xai && line.update.sessionUpdate === 'goal_updated') {
          const { status } = line.update;
          if (typeof status === 'string') notices?.goalChanged(id, status);
        }
        // The goal paused, blocked, ran out or ended with no answer running: the rows that waited for it go.
        if (
          c !== undefined &&
          line.xai &&
          line.update.sessionUpdate === 'goal_updated' &&
          !this.hosts[mode].goalRuns(id)
        )
          queueMicrotask(() => void this.drainQueue(id, false));
      },
      onTitle: (id, title) => {
        const c = conv(id);
        const named = resolveTitle(title, null);
        if (c === undefined || named === '') return;
        c.setInfo({ title: named });
        this.originChanged(id, named);
        this.emitHost({ type: 'conversations-changed' });
      },
      onModel: (id, modelId) => {
        conv(id)?.setInfo({ modelId });
        if (this.opts.browser !== undefined) void this.servedImages(modelId);
      },
      onCompaction: (id, compaction, end) => conv(id)?.compactionChanged(compaction, end),
      onHookRun: (id, hookRun) => conv(id)?.hookRunChanged(hookRun),
      onRecap: (id, recap, end) => {
        conv(id)?.recapChanged(recap, end);
        // Rows queued while it was written go once it ended, however it ended.
        if (recap === null && conv(id) !== undefined) queueMicrotask(() => void this.drainQueue(id, false));
      },
      onAutoContinue: (id) => conv(id)?.userPrompt(CONTINUE_PROMPT),
      onTurn: (id, turn) => {
        if (turn !== null) this.uiPasses.turnStarted(id);
        if (turn?.origin === 'wake') {
          this.updateLive();
          this.busyChanged();
        }
        const c = conv(id);
        if (turn?.phase === 'running') this.modelSent(turn.turnId, true);
        if (c === undefined || turn === null) return;
        notices?.working(id, turn.startedAt, turn.origin === 'wake' ? null : turn.turnId);
        if (turn.phase === 'running') this.rowStarted(c, turn.turnId, true);
        if (turn.phase === 'running' && !c.info.hot && this.hosts[mode].isHot(id)) c.setInfo({ hot: true });
        c.turnChanged(turn);
      },
      onRunState: (id, state, fileTs) => conv(id)?.runState(state, fileTs),
      onRuns: (id, runs) => {
        conv(id)?.runsChanged(runs);
        if (conv(id) !== undefined) notices?.runsChanged(id, runs.map(runFactsOf));
        this.updateLive();
        this.scheduleState();
        this.busyChanged();
      },
      onWork: () => {
        this.updateLive();
        this.scheduleState();
        this.busyChanged();
      },
      onActivity: (id, live) => conv(id)?.activityChanged(live),
      onAgentEntries: (id, event) => conv(id)?.agentEntries(event),
      onTurnEnd: (id, result: TurnResult) => {
        const c = conv(id);
        this.modelSent(result.turnId, result.unsent !== true);
        if (reachedAgent(result) && result.outcome !== 'hook-stopped') this.unstored.delete(id);
        const asked = this.planAsked.get(id);
        if (asked?.turnId === result.turnId) {
          this.planAsked.delete(id);
          if (c !== undefined && reachedAgent(result) && c.modeState()?.moves === asked.moves) {
            c.notice({ code: 'no-plan-mode', tone: 'warning' });
          }
        }
        if (c !== undefined) {
          this.rowStarted(c, result.turnId, result.unsent !== true);
          // A hook blocked the prompt: the agent stores none of it, so it leaves the thread and its text goes back to
          // the message box (not an automatic `continue`, which nobody typed).
          const blocked = result.outcome === 'hook-stopped' ? c.typedPrompt() : null;
          // A start held back by its send gate: nobody typed it and it never went, so it leaves the thread.
          const held = result.unsent === true && result.outcome === undefined && result.failure === undefined;
          if (result.unsent === true) c.promptUnsent();
          this.turnCounted(c, result);
          c.turnEnded(blocked === null || blocked.continued === true ? result : { ...result, blocked: blocked.text });
          if (blocked !== null || held) {
            c.dropTypedPrompt(hostView(this.hosts[mode], id));
            this.keepLivePictures(c);
          }
          c.info = { ...c.info, updatedAt: this.now(), hot: this.hosts[mode].isHot(id) };
          this.emitHost({ type: 'conversations-changed' });
          notices?.workEnded(id, workEndOf(result), result.wake ?? 'typed');
        }
        this.livePictures.ended(id, result.turnId);
        this.updateLive();
        this.scheduleState();
        this.busyChanged();
        // After the host's own end steps of this turn: the next row's turn starts from a settled host.
        if (c !== undefined) queueMicrotask(() => this.answerEnded(c, result.outcome));
      },
      // The rows that waited for the wake go as after a turn's end; a held list stays held.
      onWakeDropped: (id) => {
        notices?.changed(id);
        if (conv(id) !== undefined) queueMicrotask(() => void this.drainQueue(id, false));
      },
      onInteraction: (id, interaction) => {
        conv(id)?.interaction(interaction);
        if (conv(id) !== undefined) {
          notices?.requestOpened(id, interaction.id, requestWords(redactDeep(interaction, needleList(this.needles()))));
        }
        this.watchPage();
        this.scheduleState();
      },
      onInteractionClosed: (id, interactionId, reason) => {
        conv(id)?.interactionClosed(interactionId, reason);
        notices?.requestClosed(id, interactionId);
        this.watchPage();
        this.scheduleState();
        this.busyChanged();
      },
      onMcpClosed: (id, closed) => this.mcpClosed(id, closed),
      onMcpDone: (id, server) => this.mcpClosed(id, { server, mode: 'url', outcome: 'completed' }),
      onNotice: (id, notice) => conv(id)?.notice(notice),
      onNoticeCleared: (id, code) => conv(id)?.clearNotice(code),
      onSessionReady: (id) => void this.sessionReady(id),
      onCommands: (id, commands) => conv(id)?.commandsChanged(commands),
      onForkLanded: (from, copy) => this.lateFork(mode, from, copy),
      onForkFailed: (from) => this.lateForkFailed(from),
      onModeAllowed: (id, mark) => this.modeAllowed(id, mark),
      onModeMarked: (id, mark) => this.modeMarked(id, mark),
      onModeWithdrawn: (id, mark) => this.modeWithdrawn(id, mark),
      onRuleDenied: (id, denied) => void this.ruleDenied(id, denied),
      // What the model was told of a web call the user did not allow (Chat or Work); the agent keeps the note in the
      // session and sends no live copy.
      onWebDenied: (id, note) => conv(id)?.noteSent(note),
      onCold: (ids) => {
        const { state } = this.hosts[mode].modeState();
        notices?.wentCold(ids, state === 'crashed' || state === 'failed');
        for (const id of ids) {
          const c = conv(id);
          if (c !== undefined) void this.goCold(c);
        }
      },
    };
  }

  /** What a notice reads of a conversation; a held queue, or a row open for edit, starts nothing by itself. */
  private noticeFacts(id: string): ConversationFacts | null {
    const conversation = this.conversations.get(id);
    if (conversation === undefined) return null;
    const { mode } = conversation.info;
    // The notices of Personal are its own.
    if (mode === 'personal') return null;
    const host = this.hosts[mode];
    const follows =
      host.engineBusy(id) ||
      host.wakeDue(id) ||
      host.goalRuns(id) ||
      this.rewinding.has(id) ||
      (this.queues.get(id)?.next() ?? null) !== null;
    return { mode, title: conversation.shownTitle(), fromPeer: host.peerLeads(id), settled: !follows };
  }

  /** The drafts are in the thread and what became of each one is in the Gmail records: no record, and it waits. */
  private async draftWaits(id: string, since: number): Promise<boolean> {
    const { gmail } = this.opts;
    const entries = this.conversations.get(id)?.shownEntries() ?? [];
    const made = entries.filter(
      (entry) =>
        entry.kind === 'tool' &&
        entry.ts >= since &&
        entry.server === GMAIL_SERVER_NAME &&
        parseGmailResultText(entry.output ?? '')?.kind === 'draft',
    );
    if (gmail === undefined || made.length === 0) return false;
    const { drafts } = await gmail.draftsOf(id);
    return made.some((entry) => entry.kind === 'tool' && drafts[entry.id] === undefined);
  }

  /** The iMessage drafts are in the thread and what became of each one is in the iMessage records: no record, and it waits. */
  private async imessageDraftWaits(id: string, since: number): Promise<boolean> {
    const { imessage } = this.opts;
    const entries = this.conversations.get(id)?.shownEntries() ?? [];
    const made = entries.filter(
      (entry) =>
        entry.kind === 'tool' &&
        entry.ts >= since &&
        entry.server === IMESSAGE_SERVER_NAME &&
        parseIMessageResultText(entry.output ?? '')?.kind === 'draft',
    );
    if (imessage === undefined || made.length === 0) return false;
    const { drafts } = await imessage.draftsOf(id);
    return made.some((entry) => entry.kind === 'tool' && drafts[entry.id] === undefined);
  }

  /**
   * Verifies that `callId` in `conversationId` is a genuine `mlx_imessage` `send_message` draft tool call and returns
   * its server-authoritative target, chat GUID, handle, and original draft attachment path.
   */
  private async verifyIMessageDraft(
    conversationId: string,
    callId: string,
  ): Promise<{
    target: string;
    chatGuid: string | null;
    handle: string | null;
    attachmentPath: string | null;
    attachmentSha256: string | null;
    participantsSha256: string | null;
  } | null> {
    // A background run of Personal is no conversation: none is found.
    const conversation = await this.resolve(conversationId).catch(() => null);
    if (conversation === null) return null;
    if (!conversation.hasBase()) await this.loadBase(conversation).catch(() => {});
    const entries = conversation.shownEntries();
    for (let i = entries.length - 1; i >= 0; i -= 1) {
      const entry = entries[i]!;
      if (entry.kind !== 'tool' || entry.id !== callId) continue;
      if (entry.status === 'failed' || entry.server !== IMESSAGE_SERVER_NAME) return null;
      const parsedOutput = parseIMessageResultText(entry.output ?? '');
      if (parsedOutput === null || parsedOutput.kind !== 'draft') return null;
      const inputInfo = extractIMessageSendInputAttachment(entry.name, entry.input);
      if (!inputInfo.isSendMessage) return null;
      const previewAttachment = parsedOutput.draft.attachment?.trim() || null;
      let attachmentPath: string | null = null;
      if (previewAttachment !== null) {
        if (!inputInfo.parsed || inputInfo.conflict || inputInfo.attachmentPath === null) return null;
        const matchesPreview =
          previewAttachment.includes('/') || previewAttachment.includes('\\')
            ? inputInfo.attachmentPath === previewAttachment &&
              basename(inputInfo.attachmentPath) === basename(previewAttachment)
            : basename(inputInfo.attachmentPath) === previewAttachment;
        if (!matchesPreview) return null;
        attachmentPath = inputInfo.attachmentPath;
      }
      return {
        target: parsedOutput.draft.target,
        chatGuid: parsedOutput.draft.chatGuid,
        handle: parsedOutput.draft.handle,
        attachmentPath,
        attachmentSha256:
          attachmentPath === null || parsedOutput.draft.attachment === null
            ? null
            : (parsedOutput.draft.attachmentSha256 ?? null),
        participantsSha256: parsedOutput.draft.participantsSha256 ?? null,
      };
    }
    return null;
  }

  /**
   * Runs an authorized iMessage remote-control trigger in Chat (or Personal when live for verified Self-chat only)
   * and returns the assistant reply text strictly correlated to this prompt's exact turn.
   */
  private async runIMessageRemotePrompt(input: {
    chatGuid: string;
    prompt: string;
    targetAgent: IMessageRemoteControlTarget;
    isSelfChat: boolean;
    signal: AbortSignal;
  }): Promise<string | null> {
    const { chatGuid, prompt, targetAgent, isSelfChat, signal } = input;
    if (this.closed || signal.aborted) return null;

    // External allowlisted contacts can NEVER target Personal (owner memory/notes) or access private host tools.
    const effectiveTarget: IMessageRemoteControlTarget = isSelfChat ? targetAgent : 'chat';
    const isolatedExternal = !isSelfChat;
    const remoteKey = `${isSelfChat ? 'self' : 'ext'}:${chatGuid}`;

    let convId: string | null = null;
    let trackedTurnId: string | null = null;
    let pendingQueuedId: string | null = null;

    if (isSelfChat && effectiveTarget === 'personal' && this.personal !== null && this.personal.prompt !== undefined) {
      const ps = this.personal.state();
      if (ps.on && ps.isSetUp && ps.problem === null) {
        try {
          const res = await this.personal.prompt(prompt);
          convId = res.conversationId;
          if ('turnId' in res.reply) {
            trackedTurnId = res.reply.turnId;
          } else if ('queued' in res.reply) {
            pendingQueuedId = res.reply.queued;
          } else {
            return null;
          }
        } catch {
          // Fall back to Chat mode when Personal cannot run right now.
        }
      }
    }

    if (convId === null) {
      if (this.closed || signal.aborted) return null;
      const existing = this.remoteControlChats.get(remoteKey);
      if (existing !== undefined && (!isolatedExternal || this.isolatedExternalConversations.has(existing))) {
        try {
          const res = await this.prompt(
            existing,
            prompt,
            [],
            undefined,
            'queue',
            isolatedExternal,
            undefined,
            isolatedExternal ? { allowIsolatedExternal: true } : undefined,
          );
          convId = existing;
          if ('turnId' in res) {
            trackedTurnId = res.turnId;
          } else if ('queued' in res) {
            pendingQueuedId = res.queued;
          } else {
            return null;
          }
        } catch (error) {
          if (error instanceof ApiError && error.code === 'E_NOT_FOUND') {
            this.remoteControlChats.delete(remoteKey);
          } else {
            return null;
          }
        }
      }
      if (convId === null) {
        if (this.closed || signal.aborted) return null;
        try {
          const created = await this.create(
            { mode: 'chat', text: prompt },
            isolatedExternal,
            isolatedExternal ? { isolatedExternal: true } : undefined,
          );
          convId = created.conversation.id;
          trackedTurnId = created.turnId;
          this.remoteControlChats.set(remoteKey, convId);
        } catch {
          return null;
        }
      }
    }

    if (trackedTurnId === null && pendingQueuedId === null) return null;

    if (pendingQueuedId !== null) {
      this.remoteQueuedRows.add(pendingQueuedId);
    }

    // Resolve any queued row outcome that already fired during the async return microtask.
    if (trackedTurnId === null && pendingQueuedId !== null) {
      const already = this.recentQueuedOutcomes.get(pendingQueuedId);
      if (already !== undefined) {
        this.recentQueuedOutcomes.delete(pendingQueuedId);
        if ('cancelled' in already) {
          this.remoteQueuedRows.delete(pendingQueuedId);
          return null;
        }
        trackedTurnId = already.turnId;
        // Keep pendingQueuedId until the turn settles so aborting during preparing also removes any restored row.
      }
    }

    const watchedId = convId;

    const canSendReplyText = (text: string | null): string | null => {
      if (text === null) return null;
      if (isolatedExternal) {
        const conv = this.conversations.get(watchedId);
        if (conv === undefined || conv.info.mode !== 'chat') return null;
        const readSources = this.hosts.chat.sessionReadSources(watchedId);
        if (readSources.mail || readSources.imessage) return null;
      }
      return text;
    };

    return new Promise<string | null>((resolve) => {
      let settled = false;
      let aborted = false;
      let entries: TranscriptEntry[] = [];
      let minEntryIndex = 0;
      let off: (() => void) | null = null;
      let cancelTimer: ReturnType<typeof setTimeout> | null = null;

      const clearCancelTimer = (): void => {
        if (cancelTimer !== null) {
          clearTimeout(cancelTimer);
          cancelTimer = null;
        }
      };

      const finish = (text: string | null): void => {
        if (settled) return;
        settled = true;
        clearCancelTimer();
        signal.removeEventListener('abort', onAbort);
        if (pendingQueuedId !== null) {
          const qid = pendingQueuedId;
          pendingQueuedId = null;
          this.queuedTurnWaiters.delete(qid);
          if (text === null && this.queues.get(watchedId)?.row(qid) !== undefined) {
            this.removeQueuedRowForAbort(watchedId, qid);
          } else if (this.queues.get(watchedId)?.startingRowId() !== qid) {
            this.remoteQueuedRows.delete(qid);
          }
        }
        off?.();
        off = null;
        resolve(aborted ? null : canSendReplyText(text));
      };

      const beginAbort = (): void => {
        if (settled) return;
        aborted = true;
        const qid = pendingQueuedId;
        if (qid !== null) {
          this.queuedTurnWaiters.delete(qid);
          if (this.queues.get(watchedId)?.startingRowId() === qid) {
            this.abortedQueuedRows.add(qid);
          } else {
            this.removeQueuedRowForAbort(watchedId, qid);
            this.remoteQueuedRows.delete(qid);
          }
        }

        if (trackedTurnId === null || this.closed) {
          if (trackedTurnId !== null) {
            const conv = this.conversations.get(watchedId);
            const activeTurn = conv === undefined ? null : this.hosts[conv.info.mode].turnState(watchedId);
            if (activeTurn !== null && activeTurn.turnId === trackedTurnId) {
              void this.cancel(watchedId)
                .catch(() => {})
                .finally(() => {
                  if (qid !== null) this.removeQueuedRowForAbort(watchedId, qid);
                });
            } else if (qid !== null) {
              this.removeQueuedRowForAbort(watchedId, qid);
            }
          }
          finish(null);
          return;
        }

        const conv = this.conversations.get(watchedId);
        const activeTurn = conv === undefined ? null : this.hosts[conv.info.mode].turnState(watchedId);
        if (activeTurn === null || activeTurn.turnId !== trackedTurnId) {
          if (qid !== null) this.removeQueuedRowForAbort(watchedId, qid);
          finish(null);
          return;
        }

        // An active turn is running on `watchedId`: cancel it and wait for its terminal `turn: null` (or `gone`)
        // event before settling so a debounced follow-up dispatches into an idle conversation instead of a held queue.
        if (cancelTimer === null) {
          cancelTimer = setTimeout(() => {
            cancelTimer = null;
            finish(null);
          }, REMOTE_CANCEL_SETTLE_MS);
        }
        const cancelTargetTurnId = trackedTurnId;
        void this.cancel(watchedId)
          .catch(() => {})
          .finally(() => {
            if (qid !== null) this.removeQueuedRowForAbort(watchedId, qid);
            if (!settled) {
              const latestConv = this.conversations.get(watchedId);
              const latestTurn =
                latestConv === undefined ? null : this.hosts[latestConv.info.mode].turnState(watchedId);
              if (latestTurn === null || latestTurn.turnId !== cancelTargetTurnId) {
                finish(null);
              }
            }
          });
      };

      const onAbort = (): void => {
        beginAbort();
      };
      signal.addEventListener('abort', onAbort, { once: true });

      if (trackedTurnId === null && pendingQueuedId !== null) {
        const qid = pendingQueuedId;
        const stillQueued = this.queues.get(watchedId)?.row(qid) !== undefined;
        if (!stillQueued) {
          finish(null);
          return;
        }
        this.queuedTurnWaiters.set(qid, (outcome) => {
          if (settled) return;
          if ('cancelled' in outcome) {
            pendingQueuedId = null;
            finish(null);
            return;
          }
          trackedTurnId = outcome.turnId;
          if (this.closed || signal.aborted) {
            beginAbort();
            return;
          }
          // Keep pendingQueuedId until the turn reaches a terminal settled state!
          minEntryIndex = entries.length;
        });
      }

      off = this.watchConversation(watchedId, (event) => {
        if (settled) return;
        if (event.type === 'gone') {
          finish(null);
          return;
        }
        if (event.type === 'sync') {
          entries = [...event.entries];
          if (trackedTurnId !== null && event.turn === null && event.lastEnd?.turnId === trackedTurnId) {
            if (aborted) {
              finish(null);
            } else {
              const ok = event.lastEnd.outcome === 'completed' || event.lastEnd.outcome === 'output-limit';
              finish(ok ? extractLastAssistantText(entries.slice(minEntryIndex)) : null);
            }
          }
          return;
        }
        if (event.type === 'ops') {
          if (aborted) return;
          for (const op of event.ops) {
            if (op.op === 'push') {
              entries.push(op.entry);
            } else if (op.op === 'text') {
              const cur = entries[op.index];
              if (cur !== undefined && (cur.kind === 'assistant' || cur.kind === 'thinking')) {
                entries[op.index] = {
                  ...cur,
                  text: `${cur.text}${op.append}`,
                  ...(op.endTs === undefined ? {} : { endTs: op.endTs }),
                };
              }
            } else if (op.op === 'set') {
              entries[op.index] = op.entry;
            }
          }
          return;
        }
        if (event.type === 'turn') {
          if (event.turn === null && trackedTurnId !== null && event.turnId === trackedTurnId) {
            if (aborted) {
              finish(null);
            } else {
              const ok = event.outcome === 'completed' || event.outcome === 'output-limit';
              finish(ok ? extractLastAssistantText(entries.slice(minEntryIndex)) : null);
            }
          }
        }
      });
      if (settled) {
        off();
        off = null;
        return;
      }
      if (this.closed || signal.aborted) {
        beginAbort();
      }
    });
  }

  /**
   * A user turn's reply whose count is its answer's own: the conversation shows it as measured, and its context record
   * keeps it with the split the agent gives now. A wake has no reply.
   */
  private turnCounted(conversation: Conversation, result: TurnResult): void {
    const counted = measuredReply(result);
    if (counted === null) return;
    conversation.answerCounted(counted.used);
    const { id, mode, modelId } = conversation.info;
    if (modelId === '') return;
    const record = this.hosts[mode].contextInfo(id).then((info): ContextRecord => ({
      v: 1,
      promptId: counted.promptId,
      used: counted.used,
      model: modelId,
      at: this.now(),
      parts: recordParts(info),
    }));
    void this.contextStore.write(id, record).catch(() => {});
  }

  /** Hot → cold: attached pages get a fresh `sync` read from disk; with none attached the base is dropped. */
  private async goCold(conversation: Conversation): Promise<void> {
    conversation.info = { ...conversation.info, hot: false };
    conversation.agentUnloaded();
    if (conversation.listeners === 0) {
      conversation.dropBase();
      this.keepLivePictures(conversation);
      return;
    }
    conversation.flush();
    const version = conversation.baseVersion;
    const [detail, record] = await Promise.all([
      this.readSession(conversation.info.id).catch(() => null),
      this.contextStore.read(conversation.info.id),
    ]);
    const host = this.hosts[conversation.info.mode];
    const id = conversation.info.id;
    if (host.isHot(id)) return;
    // A prompt sent during the read is in the base and not on disk yet: a reseed would drop it.
    const reseed = detail !== null && !host.isBusy(id) && conversation.baseVersion === version;
    if (reseed) this.seedFromDisk(conversation, detail, record);
    conversation.resync(hostView(host, id));
    this.keepLivePictures(conversation);
  }

  /** Live pictures last while a view of their conversation shows their message. */
  private keepLivePictures(conversation: Conversation): void {
    const refs = new Set<string>();
    for (const entry of conversation.shownEntries()) {
      if (entry.kind === 'user' && entry.picturesRef !== undefined) refs.add(entry.picturesRef);
    }
    this.livePictures.keep(conversation.info.id, refs);
  }

  /** Confirmed on-disk presence for delete recovery: never treats an incomplete scan as proof of deletion. */
  private sessionPresence(mode: ChatMode, id: string): DeletingShotState {
    if (this.unstored.has(id)) return 'live';
    const readers = { chat: this.chatReader, work: this.workReader, personal: this.personalReader };
    const scanned = scanSessionDirs(readers[mode].sessionsRoot);
    if (scanned.dirs.has(id)) return 'live';
    return scanned.complete ? 'deleted' : 'unknown';
  }

  /** Kept tool call ids from `updates.jsonl` (rewinds applied); null when unreadable, non-regular, or over cap. */
  private async readKeptToolCalls(mode: ChatMode, id: string): Promise<Set<string> | null> {
    let fh;
    try {
      const dir = this.sessionDir(mode, id);
      if (dir === null) return null;
      const path = join(dir, 'updates.jsonl');
      const lst = await lstat(path);
      if (!lst.isFile() || lst.isSymbolicLink() || lst.size > MAX_UPDATES_BYTES) return null;
      fh = await open(path, fsConstants.O_RDONLY | (fsConstants.O_NOFOLLOW ?? 0));
      const fst = await fh.stat();
      if (!fst.isFile() || fst.size > MAX_UPDATES_BYTES) return null;
      const buf = await fh.readFile();
      if (buf.length > MAX_UPDATES_BYTES) return null;
      return keptToolCallIds(buf.toString('utf8'));
    } catch {
      return null;
    } finally {
      await fh?.close().catch(() => {});
    }
  }

  /** Drops sidecar browser screenshots from before the rewind whose tool call was cut by it. */
  private async pruneShots(
    mode: ChatMode,
    id: string,
    onlyFiles: ReadonlySet<string> | null,
    onlyCalls: ReadonlySet<string> | null,
  ): Promise<void> {
    if (onlyFiles !== null && onlyFiles.size === 0 && onlyCalls !== null && onlyCalls.size === 0) return;
    const keepIds = await this.readKeptToolCalls(mode, id);
    // Preserve screenshots when the retained call set cannot be confirmed from disk.
    if (keepIds === null) return;
    const byCall = this.shotSizes.get(id);
    if (byCall !== undefined) {
      for (const callId of byCall.keys()) {
        if ((onlyCalls === null || onlyCalls.has(callId)) && !keepIds.has(callId)) byCall.delete(callId);
      }
      if (byCall.size === 0) this.shotSizes.delete(id);
    }
    pruneBrowserShots(this.opts.paths.browserShots, id, keepIds, onlyFiles ?? undefined);
  }

  /**
   * The disk ref of a message this app run sent, read as a rewind reads its target: by order and text against the
   * stored prompts. Null when the message is gone from the view or the disk has no sure pair for it.
   */
  private async pictureDiskRef(id: string, ref: string): Promise<string | null> {
    const conversation = this.conversations.get(id);
    if (conversation === undefined) return null;
    const detail = await this.readSession(id);
    if (detail === null || this.conversations.get(id) !== conversation) return null;
    const view = conversation.shownEntries();
    const at = view.findIndex((entry) => entry.kind === 'user' && entry.picturesRef === ref);
    if (at === -1) return null;
    const needles = needleList(this.needles());
    const target = targetOf(
      view,
      detail.transcript,
      at,
      (text) => redactText(text, needles),
      conversation.unsentPrompts(),
    );
    return 'refused' in target ? null : diskPicturesRef(target.target);
  }

  private installDone(result: 'idle' | 'failed'): void {
    this.install = result;
    this.scheduleState();
  }

  /**
   * The live watcher (it feeds the endpoint check) is open while a turn, wake, run, helper, command or monitor is
   * live, a background run of Personal with them, or a host stream is attached.
   */
  private updateLive(): void {
    const live = this.opts.live;
    if (live === undefined || this.closed) return;
    const wanted =
      this.hostSinks.size > 0 ||
      this.hosts.personal.hasTurns() ||
      LISTED_MODES.some((mode) => {
        const state = this.hosts[mode].modeState();
        return state.turnsInFlight > 0 || state.background > 0 || state.tasks > 0;
      });
    if (wanted && this.liveOff === null) {
      this.liveOff = live.subscribe((event) => {
        if (event.type === 'runtime') this.onRuntimeEvent();
      });
    } else if (!wanted && this.liveOff !== null) {
      this.liveOff();
      this.liveOff = null;
    }
  }

  private busyChanged(): void {
    try {
      this.opts.onBusyChange?.();
    } catch {
      // A notice to MAIN never changes a turn.
    }
  }

  /** A running agent's list replaces each listed model's levels; other models keep theirs. */
  private rememberLevels(models: ReturnType<AgentHost['models']>): void {
    if (models === null) return;
    for (const m of models) this.levels.set(m.modelId, m.thinking);
  }

  /**
   * A served model's levels: an agent's list, else the levels of its family (narrowed by the checkpoint's discovered
   * `reasoningEfforts` to match `/v1/models`); none when the endpoint names no family.
   */
  private thinkingOf(model: InferenceEndpoint['models'][number]): ModelThinking | null | undefined {
    if (this.levels.has(model.name)) return this.levels.get(model.name);
    return model.modelType === undefined ? undefined : levelsFor(model.modelType, model.reasoningEfforts);
  }

  /** A running agent's list replaces each listed model's window (a null drops it); other models keep theirs. */
  private rememberWindows(models: ReturnType<AgentHost['models']>): void {
    if (models === null) return;
    let changed = false;
    for (const { modelId, contextTokens } of models) {
      if (contextTokens === null ? !this.windows.has(modelId) : this.windows.get(modelId) === contextTokens) continue;
      if (contextTokens === null) this.windows.delete(modelId);
      else this.windows.set(modelId, contextTokens);
      changed = true;
    }
    if (!changed) return;
    const path = this.opts.paths.modelWindows;
    const root = this.opts.paths.root;
    this.windowsWrite = this.windowsWrite
      .then(async () => {
        await mkdir(root, { recursive: true, mode: 0o700 });
        await writeModelWindows(path, this.windows);
      })
      .catch(() => {});
  }

  private emitHost(event: ChatHostEvent): void {
    for (const sink of Array.from(this.hostSinks)) sink(event);
  }

  private scheduleState(): void {
    if (this.closed || this.hostSinks.size === 0 || this.stateTimer !== null) return;
    this.stateTimer = setTimeout(() => {
      this.stateTimer = null;
      void this.state().then(
        (state) => this.emitHost({ type: 'state', state }),
        () => {},
      );
    }, this.opts.stateCoalesceMs ?? STATE_COALESCE_MS);
  }

  private modeState(mode: ChatMode): AgentModeState {
    const state = this.hosts[mode].modeState();
    if (mode === 'chat' && !this.chatSkillOk) {
      return { ...state, state: 'blocked', failure: chatFailure('skill-bundle-corrupt') };
    }
    return state;
  }

  private async readLive(): Promise<RuntimeLive | null> {
    try {
      return (await this.opts.live?.readNow()) ?? null;
    } catch {
      return null;
    }
  }

  /** The loads the app's engine runs now, from its heartbeat. */
  private async engineLoading(pid: number): Promise<RuntimeLive['processes'][number]['loading']> {
    const live = await this.readLive();
    return live?.processes.find((p) => p.status === 'running' && p.pid === pid)?.loading ?? [];
  }

  private async computeState(): Promise<ChatHostState> {
    const read = ++this.imagesReads;
    const endpoint = await this.endpoint();
    const live = await this.readLive();
    // Before the size reads: a sleeping drive must not hold the screenshot answers back.
    const images = this.imagesOf(endpoint, live);
    if (endpoint !== null) this.keepImages(read, images, true);
    // Only the endpoint file's engine: the app never selects on a terminal `mlx serve` or `mlx launch` engine.
    const running = live?.processes.filter((p) => p.status === 'running' && p.pid === endpoint?.pid) ?? [];
    const loading = running.flatMap((p) => p.loading).sort((a, b) => a.startedAt - b.startedAt);
    const supervisor = live?.supervisor?.state;
    const inference: ChatHostState['inference'] =
      endpoint !== null
        ? loading.length > 0
          ? 'loading'
          : 'ready'
        : supervisor === 'starting' || supervisor === 'restarting'
          ? 'starting'
          : 'stopped';
    const served = (endpoint?.models ?? []).filter((m) => !isDecisionModel(m));
    if (endpoint !== null && endpoint.pid !== this.sizesPid) {
      this.sizes.clear();
      this.sizesPid = endpoint.pid;
    }
    const sizes = await Promise.all(served.map((m) => this.diskSize(m.path)));
    const inMemory = new Map<string, RuntimeLiveModel>();
    const unloaded = this.unloaded;
    for (const process of running) {
      const stale = unloaded !== null && process.pid === unloaded.pid && process.ts < unloaded.at;
      if (unloaded !== null && process.pid === unloaded.pid && !stale) this.unloaded = null;
      for (const model of process.models)
        if (!stale || !unloaded.names.has(model.name)) inMemory.set(model.name, model);
    }
    const engineHost =
      endpoint === null
        ? undefined
        : this.opts.engineHost === undefined
          ? { totalMemBytes: totalmem(), platform: process.platform }
          : this.opts.engineHost();
    const order = new Map<string, number>();
    const marked = new Set<number>();
    const models = served.map((m, index) => {
      const thinking = this.thinkingOf(m);
      const catalog = recommendedCatalogMeta(m);
      const rank =
        catalog === undefined || engineHost === undefined ? -1 : buildRank(m, catalog.recommendedOrder, engineHost);
      if (catalog !== undefined) order.set(m.name, catalog.recommendedOrder * 100 + (rank === -1 ? 99 : rank));
      // Two copies of the recommended build: one mark.
      const isRecommendedBuild = catalog !== undefined && rank === 0 && !marked.has(catalog.recommendedOrder);
      if (isRecommendedBuild) marked.add(catalog.recommendedOrder);
      return {
        id: m.name,
        base: m.base,
        variant: m.variant,
        format: m.format,
        contextTokens: this.windows.get(m.name) ?? null,
        sizeBytes: sizes[index]!,
        images: images.get(m.name) ?? false,
        family: m.modelType ?? null,
        ...(thinking === undefined ? {} : { thinking }),
        ...(catalog === undefined ? {} : catalog),
        ...(isRecommendedBuild ? { recommendedBuild: true } : {}),
      };
    });
    const resident: ChatHostState['resident'] = [];
    const answers: ChatHostState['answers'] = [];
    for (const [index, m] of served.entries()) {
      const live = inMemory.get(m.name);
      if (live === undefined) continue;
      resident.push({ modelId: m.name, sizeBytes: sizes[index]! });
      let lastStart: number | null = null;
      for (const process of running)
        for (const turn of process.turns)
          if (turn.model === m.name && (lastStart === null || turn.startedAt > lastStart)) lastStart = turn.startedAt;
      answers.push({
        modelId: m.name,
        inFlight: live.inFlight,
        maxConcurrent: live.maxConcurrent,
        queued: live.queued,
        lastStart,
      });
    }
    const requests: ChatHostState['requests'] = running
      .flatMap((p) => p.turns)
      .sort((a, b) => a.startedAt - b.startedAt)
      .map((turn) => ({
        session: turn.clientSession,
        modelId: turn.model,
        phase: turn.phase,
        startedAt: turn.startedAt,
        prefillDone: turn.prefillDone,
        prefillTotal: turn.prefillTotal,
        cachedTokens: turn.cachedTokens,
        generated: turn.generatedTokens,
      }));
    const agent = this.agentState();
    const appEnds = [...(await this.appEnds)];
    const servedModel = (id: string | null | undefined): string | null =>
      models.some((model) => model.id === id) ? id! : null;
    // A heartbeat written before the last message left can still name the model that its load replaced.
    const isHeartbeatOld = running.every((process) => process.ts < this.sentAt);
    const active: ChatHostState['active'] = [];
    for (const mode of LISTED_MODES) {
      for (const a of this.hosts[mode].active()) {
        active.push({
          conversationId: a.sessionId,
          mode,
          busy: a.busy,
          promptedAt: a.promptedAt,
          waiting: a.waiting,
          asks: a.asks,
          background: a.background,
          helpers: a.helpers,
          tasks: a.tasks,
          op: a.op,
        });
      }
    }
    const busyIds = new Set(active.filter((a) => a.busy).map((a) => a.conversationId));
    const inUse = resident.map((entry) => entry.modelId);
    const isChats = (id: string): boolean => servedModel(id) !== null && !this.personalModels.has(id);
    const everyModel = models.map((model) => model.id);
    this.startModel =
      servedModel([...this.sendingModels.values()].at(-1)) ??
      (isHeartbeatOld ? servedModel(this.sentModel) : null) ??
      firstOf(inUse.filter(isChats), order) ??
      loading.find((load) => isChats(load.model))?.model ??
      servedModel(this.sentModel) ??
      firstOf(everyModel, order);
    return {
      inference,
      loading: loading.map((load) => ({
        modelId: load.model,
        startedAt: load.startedAt,
        phase: load.phase,
        stepsDone: load.stepsDone,
        steps: load.steps,
      })),
      resident,
      answers,
      requests,
      models,
      defaultModelId: this.startModel,
      agent,
      modes: {
        chat: this.modeState('chat'),
        work: this.modeState('work'),
        personal: this.modeState('personal'),
      },
      providers: this.providers.summary(),
      gmail: this.opts.gmail?.state() ?? GMAIL_UNAVAILABLE,
      imessage: this.opts.imessage?.state() ?? IMESSAGE_UNAVAILABLE,
      active,
      unlisted: [...this.unstored].flatMap((id) => {
        const c = this.conversations.get(id);
        return c === undefined || !busyIds.has(id) ? [] : [c.publicInfo()];
      }),
      permissionRaised: [...this.permissionModes].map(([id, mode]) => ({ id, mode })),
      permissionDraft: this.draft.shown(),
      permissionDefault: this.workSettings.defaultPermissionMode,
      tempRoot: typedTop(this.tempRoots[0]),
      tempTop: this.tempRoots[0]?.top ?? null,
      scratchRoot: this.scratch,
      pdfTool: { chat: false, work: await this.pdfToolWork() },
      appEnds,
    };
  }

  /**
   * Whether a served model takes images, as {@link computeState} answers it, from the endpoint and the heartbeat only:
   * the state waits on the size of every served model, and a sleeping drive must not hold a session start. The answer
   * is kept for the broker's check of each screenshot. Past {@link IMAGES_WAIT_MS}: the last answer kept, else false.
   */
  private async servedImages(modelId: string): Promise<boolean> {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const late = new Promise<null>((resolve) => {
      timer = setTimeout(() => resolve(null), IMAGES_WAIT_MS);
    });
    const answer = async (): Promise<boolean> => {
      const read = ++this.imagesReads;
      const [endpoint, live] = await Promise.all([this.endpoint(), this.readLive()]);
      if (endpoint === null) return this.modelImages.get(modelId)?.images === true;
      const images = this.imagesOf(endpoint, live).get(modelId);
      if (images !== undefined) this.keepImages(read, new Map([[modelId, images]]), false);
      // A read that began after this one and answered first wins.
      const kept = this.modelImages.get(modelId);
      return kept !== undefined && kept.read >= read && kept.images;
    };
    try {
      return (await Promise.race([answer(), late])) ?? this.modelImages.get(modelId)?.images === true;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  /** Refreshes `modelImages` from the endpoint and heartbeat, without waiting on model disk sizes. */
  private async refreshImages(): Promise<void> {
    const read = ++this.imagesReads;
    const [endpoint, live] = await Promise.all([this.endpoint(), this.readLive()]);
    if (endpoint !== null) this.keepImages(read, this.imagesOf(endpoint, live), true);
  }

  /**
   * Whether each model the endpoint serves takes images: by its engine's heartbeat, else by the endpoint. A heartbeat
   * written before the last unload does not name the models that unload dropped.
   */
  private imagesOf(endpoint: InferenceEndpoint | null, live: RuntimeLive | null): Map<string, boolean> {
    const out = new Map<string, boolean>();
    if (endpoint === null) return out;
    const unloaded = this.unloaded;
    const heard = new Map<string, boolean | null>();
    for (const process of live?.processes ?? []) {
      if (process.status !== 'running' || process.pid !== endpoint.pid) continue;
      const stale = unloaded !== null && process.pid === unloaded.pid && process.ts < unloaded.at;
      for (const model of process.models)
        if (!stale || !unloaded.names.has(model.name)) heard.set(model.name, model.images);
    }
    for (const m of endpoint.models) if (!isDecisionModel(m)) out.set(m.name, heard.get(m.name) ?? m.images ?? false);
    return out;
  }

  /** The answers of read number `read`; `whole` drops the models it did not list. A later read's answer stays. */
  private keepImages(read: number, answers: ReadonlyMap<string, boolean>, whole: boolean): void {
    for (const [id, kept] of this.modelImages)
      if (whole && kept.read < read && !answers.has(id)) this.modelImages.delete(id);
    for (const [id, images] of answers) {
      const kept = this.modelImages.get(id);
      if (kept === undefined || kept.read < read) this.modelImages.set(id, { images, read });
    }
  }

  /** The size on disk of a model path, read once per path; null when it cannot be read. */
  private diskSize(path: string): Promise<number | null> {
    let size = this.sizes.get(path);
    if (size === undefined) {
      size = (this.opts.modelSize ?? modelSize)(path).catch(() => null);
      this.sizes.set(path, size);
    }
    return size;
  }

  private agentState(): ChatHostState['agent'] {
    let resolved: AgentResolution;
    try {
      resolved = this.opts.resolveAgent();
    } catch {
      resolved = { launch: { failure: 'agent-missing' }, source: 'none', tag: null };
    }
    const launch = resolved.launch;
    const failure = 'failure' in launch ? launch.failure : null;
    return {
      binary: failure === 'agent-missing' ? 'missing' : failure === 'agent-too-old' ? 'too-old' : 'ok',
      source: resolved.source,
      tag: resolved.tag,
      minTag: MLX_AGENT_MIN_RELEASE,
      versionVerified: 'failure' in launch ? false : launch.versionVerified,
      install: this.install,
      canInstall: this.opts.installAgent !== undefined,
    };
  }
}

/** The id with the lowest `order`; ids without one come last, in their own order. Null for no ids. */
function firstOf(ids: readonly string[], order: ReadonlyMap<string, number>): string | null {
  const at = (id: string): number => order.get(id) ?? Number.MAX_SAFE_INTEGER;
  return ids.reduce<string | null>((best, id) => (best === null || at(id) < at(best) ? id : best), null);
}

interface RecommendedCatalogMeta {
  recommended: true;
  recommendedOrder: number;
  description: string;
}

function chatCatalog(platform: NodeJS.Platform) {
  return MODEL_CATALOG.filter(
    (entry) => !entry.hidden && (entry.category ?? 'chat') === 'chat' && catalogSupportedOnPlatform(entry, platform),
  );
}

function recommendedChatByLabel(platform: NodeJS.Platform = process.platform): Map<string, RecommendedCatalogMeta> {
  return new Map<string, RecommendedCatalogMeta>(
    chatCatalog(platform).map((entry, index) => [
      entry.label.toLowerCase(),
      { recommended: true, recommendedOrder: index, description: entry.description },
    ]),
  );
}

const RECOMMENDED_CHAT_BY_LABEL = recommendedChatByLabel();

/**
 * The place of a served model among the builds its catalog entry offers on `host`: 0 is the recommended build, -1 none
 * of them, `Infinity` a model that needs more memory or a larger GPU than `host` has. A GGUF file names its build; one
 * folder can hold more than one. A SafeTensors build is its folder.
 */
export function buildRank(
  model: { name: string; variant: string; format: 'gguf' | 'mlx' },
  entryOrder: number,
  host: EngineHost,
): number {
  const entry = chatCatalog(process.platform)[entryOrder];
  if (entry === undefined) return -1;
  const fitsGpu = (build: CatalogBuild): boolean =>
    host.gpu === undefined ||
    catalogBuildSupportedOnHost({ minGpuMemoryGb: build.minGpuMemoryGb }, host.platform, host.gpu);
  if (!catalogFitsMemory(entry, host.totalMemBytes) || !entry.builds.some(fitsGpu)) return Infinity;
  // `settleVariants` adds the id to the label of a second copy.
  const copy = ` (${model.name})`;
  const label = model.variant.endsWith(copy) ? model.variant.slice(0, -copy.length) : model.variant;
  const own = (model.format === 'gguf' ? label : model.name).toLowerCase();
  const isOwn = (build: CatalogBuild): boolean =>
    (model.format === 'gguf' ? build.id.toLowerCase() : catalogBuildSlug(build, host.platform)) === own;
  const rank = catalogBuildsForHost(entry, host.totalMemBytes, host.platform, host.gpu).findIndex(isOwn);
  if (rank !== -1) return rank;
  const build = entry.builds.find(isOwn);
  return build === undefined || (fitsGpu(build) && catalogFitsMemory(build, host.totalMemBytes)) ? -1 : Infinity;
}

export function recommendedCatalogMeta(
  model: {
    name: string;
    base: string;
    path: string;
  },
  platform: NodeJS.Platform = process.platform,
): RecommendedCatalogMeta | undefined {
  const byLabel = platform === process.platform ? RECOMMENDED_CHAT_BY_LABEL : recommendedChatByLabel(platform);
  const pathBase = basename(model.path);
  const parentDir = dirname(model.path);
  const slugs = [
    pathBase,
    ...(pathBase.toLowerCase().endsWith('.gguf') ? [basename(parentDir), basename(dirname(parentDir))] : []),
    model.name,
  ];
  for (const raw of slugs) {
    const slug = raw.trim().toLowerCase();
    if (slug === '' || slug === '.' || slug === '..') continue;
    const target = catalogTargetForSlug(slug, platform);
    if (
      target !== undefined &&
      target.kind === 'build' &&
      !target.entry.hidden &&
      (target.entry.category ?? 'chat') === 'chat'
    ) {
      const meta = byLabel.get(target.entry.label.toLowerCase());
      if (meta !== undefined) return meta;
    }
  }
  const baseKey = model.base.trim().toLowerCase();
  return baseKey === '' ? undefined : byLabel.get(baseKey);
}

async function pickEngramFileInDir(engramDir: string): Promise<{ found: boolean; path: string | undefined }> {
  let names: string[];
  try {
    names = await readdir(engramDir);
  } catch {
    return { found: false, path: undefined };
  }
  const candidates: string[] = [];
  for (const candidate of names) {
    if (!isGgufEngramName(candidate)) continue;
    try {
      if ((await stat(join(engramDir, candidate))).isFile()) candidates.push(candidate);
    } catch {
      continue;
    }
  }
  if (candidates.length === 0) return { found: false, path: undefined };
  const picked = pickGgufEngramName(candidates);
  return { found: true, path: picked === undefined ? undefined : join(engramDir, picked) };
}

async function findEngramSidecarPath(dir: string): Promise<string | undefined> {
  const sibling = await pickEngramFileInDir(join(dir, 'engram'));
  if (sibling.found) return sibling.path;
  const parent = dirname(dir);
  if (parent !== dir) {
    const parentResult = await pickEngramFileInDir(join(parent, 'engram'));
    if (parentResult.found) return parentResult.path;
  }
  return undefined;
}

/**
 * Bytes of a model path: every part the loader opens for a split GGUF (including a paired standalone Engram sidecar
 * when the final shard is replaced by `engram/*engram*.gguf_file`), else {@link pathSize}. Null for a split set the
 * loader cannot open, so it is never the smallest build.
 */
async function modelSize(path: string): Promise<number | null> {
  const name = basename(path);
  const split = parseGgufFileName(name);
  if (split === undefined || split.stem.length === name.length - '.gguf'.length) return pathSize(path, 0);
  const dir = dirname(path);
  const siblings = await readdir(dir);
  const parts = ggufSplitPartNames(name, siblings);
  let partPaths: string[];
  if (parts !== undefined) {
    partPaths = parts.map((part) => join(dir, part));
  } else {
    const prefix = ggufSplitPrefixPartNames(name, siblings);
    if (prefix === undefined) return null;
    const engramPath = await findEngramSidecarPath(dir);
    if (engramPath === undefined) return null;
    partPaths = [...prefix.map((part) => join(dir, part)), engramPath];
  }
  const infos = await Promise.all(partPaths.map((partPath) => stat(partPath)));
  if (!infos.every((info) => info.isFile())) return null;
  return infos.reduce((total, info) => total + info.size, 0);
}

/** Bytes of a file, or of every file under a folder (links are followed, two levels at most). */
async function pathSize(path: string, depth: number): Promise<number> {
  const info = await stat(path);
  if (!info.isDirectory()) return info.size;
  if (depth >= 2) return 0;
  let total = 0;
  for (const name of await readdir(path)) total += await pathSize(join(path, name), depth + 1);
  return total;
}

function infoOf(detail: SessionDetailResponse, mode: ChatMode, hot: boolean): ConversationInfo {
  const s = detail.session;
  return {
    id: s.id,
    mode,
    title: mode === 'personal' ? PERSONAL_TITLE : agentTitle(s.title),
    cwd: mode === 'work' ? s.cwd : null,
    modelId: s.model ?? '',
    createdAt: epochOf(s.createdAt),
    updatedAt: epochOf(s.lastActiveAt),
    hot,
    permissionMode: 'ask',
    ...(s.kind === 'fork' && s.parent !== null
      ? { forkOf: { id: s.parent.id, title: s.parent.title === null ? null : agentTitle(s.parent.title) } }
      : {}),
  };
}

/**
 * Lists every non-dot session directory name under `<sessionsRoot>/<encodedCwd>/` so delete recovery distinguishes
 * confirmed absence (`complete: true` and not in `dirs`) from an incomplete/unreadable scan (`complete: false`), and
 * treats any existing session folder as live even when its `summary.json` is unreadable or its id is ambiguous.
 */
function scanSessionDirs(sessionsRoot: string): { dirs: Set<string>; complete: boolean } {
  const dirs = new Set<string>();
  let cwdEntries;
  try {
    cwdEntries = readdirSync(sessionsRoot, { withFileTypes: true });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { dirs, complete: true };
    return { dirs, complete: false };
  }
  let complete = true;
  for (const cwdEntry of cwdEntries) {
    if (cwdEntry.name.startsWith('.')) continue;
    if (cwdEntry.isSymbolicLink()) {
      complete = false;
      continue;
    }
    if (!cwdEntry.isDirectory()) continue;
    let sessionEntries;
    try {
      sessionEntries = readdirSync(join(sessionsRoot, cwdEntry.name), { withFileTypes: true });
    } catch {
      complete = false;
      continue;
    }
    for (const entry of sessionEntries) {
      if (entry.name.startsWith('.')) continue;
      if (entry.isDirectory() || entry.isSymbolicLink()) dirs.add(entry.name);
    }
  }
  return { dirs, complete };
}
