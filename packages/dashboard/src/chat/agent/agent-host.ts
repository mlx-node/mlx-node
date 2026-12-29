/**
 * One agent process per mode, shared by all conversations of that mode: lazy start, start-up self-check, the
 * post-create guard, turns with their caps, permission answers, idle stop, stale restart and crash handling.
 *
 * Every request field is built here. Agent text (stderr, error messages, update payloads) is never logged and never
 * becomes a failure message: failures carry fixed text per code.
 */

import { randomUUID } from 'node:crypto';
import { existsSync, unlinkSync } from 'node:fs';
import { chmod, mkdir, realpath, rm } from 'node:fs/promises';
import { homedir, totalmem, userInfo } from 'node:os';
import { basename, join } from 'node:path';

import { compareReleaseTags, MLX_AGENT_MIN_RELEASE, type AgentInstallProbe } from '@mlx-node/agent/binary';
import type { AutoCompactLimits } from '@mlx-node/server/host/auto-compact';

import { readRunState, type RunState } from '../../agent-sessions/run-state.js';
import {
  findRun,
  NOTICE_TEXT_CHARS,
  parseUpdates,
  promptModels,
  runsNamed,
  toolOutputCut,
  truncateField,
  WAKE_PROMPT_ID,
  wakeCause,
  workflowCommand,
  type PromptModels,
  type UpdateLine,
} from '../../agent-sessions/transcript.js';
import type { TranscriptEntry } from '../../agent-sessions/types.js';
import type { RuntimeLive } from '../../live.js';
import type { LoginsSource } from '../../onepassword/agent-logins.js';
import type { AccountsOn, PersonalAgentSource } from '../../personal/ports.js';
import type { AccountSource, JobReads } from '../../personal/types.js';
import {
  ACP_TIMEOUTS,
  AcpRpcError,
  AcpSoftTimeoutError,
  METHOD_NOT_FOUND,
  type AcpClient,
  type ProtocolErrorReason,
} from '../acp/client.js';
import {
  isRecord,
  readAskSignal,
  readCommandList,
  readCommandsUpdate,
  readCompaction,
  endsOnAnswer,
  readEffortConfig,
  readForkResult,
  readHookRun,
  readInitialize,
  readInterject,
  readModelSwitch,
  readMonitorEvent,
  readPermissionRequest,
  readPromptResult,
  readRecapAck,
  readRewindResult,
  readRunningSubagents,
  readScheduleDelete,
  readServerStatus,
  readSessionInfo,
  readSessionReply,
  readSessionUpdate,
  readSpawnedChild,
  readSubagentCancel,
  readSubagentMessage,
  readSubagentProgress,
  readTitle,
  readWorkflowCall,
  readWorkflowStop,
  readTaskKill,
  readWorkflowUpdate,
  type CompactionUpdate,
  type InitializeFacts,
  type PermissionRequest,
  type SessionInfoFacts,
  type WorkflowUpdate,
} from '../acp/messages.js';
import { AgentProcess, spawnAgent, type AgentExit, type SpawnAgent } from '../acp/process.js';
import type { AttachmentInput } from '../attachment-rule.js';
import { callSignature, type BrowserGrant } from '../browser-host/broker.js';
import { ledgerAdds, type LedgerAdd } from '../browser-host/format.js';
import type { BrowserSource } from '../browser-host/service.js';
import type { BrowserCall } from '../browser/args.js';
import type { RefSeen } from '../browser/main-wire.js';
import { TAB_CLOSED_REASON } from '../browser/result-text.js';
import {
  allowedCommands,
  checkCommand,
  readCommands,
  withoutAppWorkflow,
  type AgentCommand,
  type AppWorkflow,
} from '../commands.js';
import { withoutFileMarks } from '../file-marks.js';
import type { GithubSource } from '../github-account/source.js';
import { GITHUB_SERVER_NAME, type GithubServerInput } from '../github/profile.js';
import type { GmailSource } from '../gmail-account/source.js';
import type { IMessageSource } from '../imessage-account/source.js';
import {
  ensureChatDirs,
  ensureWorkProcessDir,
  pluginDir,
  removeChatPromptHistory,
  removeChatSearchIndex,
  removeStaleLedgers,
  writeFileAtomic,
  writeWorkGuard,
  writeWorkWebGuardFlag,
  type ChatPaths,
} from '../paths.js';
import { PERSONAL_SERVER_NAME, type PersonalServerInput } from '../personal/profile.js';
import type { ProviderSource } from '../providers/source.js';
import type { ProviderId } from '../providers/types.js';
import { needleList } from '../redact.js';
import { BROWSER_SKILL_BUNDLE, BROWSER_SKILL_FILE, HELP_SKILL_BUNDLE, HELP_SKILL_FILE } from '../skills/manifest.js';
import { stepLevel } from '../thinking-levels.js';
import { EFFORT_CONFIG_ID, modelThinking } from '../thinking.js';
import {
  CONTINUE_PROMPT,
  type AgentModeState,
  type AgentWatchAnswer,
  type AutoAsk,
  type BrowserInteraction,
  type CompactionState,
  type CompactOutcome,
  type HookRunState,
  type PermissionMark,
  type PermissionMode,
  type ChatFailure,
  type ChatFailureCode,
  type ChatMode,
  type CommandView,
  type ConversationNotice,
  type Interaction,
  type LiveActivity,
  type LoginInteraction,
  type McpFieldError,
  type McpInteraction,
  type ModelSwitch,
  type ModelThinking,
  type PermissionInteraction,
  type WebInteraction,
  type RecapEnd,
  type RecapState,
  type RewindFileState,
  type RewindMode,
  type RunBy,
  type RunView,
  SUBAGENT_MESSAGE_MAX_BYTES,
  type SubagentMessageResult,
  type ThinkingLevel,
  type TurnOutcome,
  type TurnState,
} from '../types.js';
import { withUiFallback } from '../ui/note.js';
import type { WebGateGrant, WebGateTool } from '../web/gate-file.js';
import { parseWebResultText, type WebResult } from '../web/result-text.js';
import { webGateSignature } from '../web/tools.js';
import { editLanding, type WorkFolderCheck } from '../work-folder.js';
import { aboutSession, machineFacts, modelSwitchNote, type MachineFacts, type ModelFacts } from './about.js';
import { ActivityTracker, type ScheduleDeleting, wakeDueOf, type WakeDue } from './activity-tracker.js';
import { AddressLedger, saveGateFile, writeLedgerFile } from './address-ledger.js';
import { type AgentEntriesEvent, AgentWatches, readAgentUpdates, readAgentUpdatesSync } from './agent-watch.js';
import { foldName } from './auto-scan.js';
import {
  autoFacts,
  changesFolder,
  decideAuto,
  staysBehind,
  type AutoAskDetail,
  type AutoDecision,
  type AutoFacts,
} from './auto.js';
import { agentPath, type WorkPlace } from './command-flags.js';
import {
  acceptReply,
  LINK_ACCEPT,
  linkInteraction,
  MCP_CANCEL,
  MCP_DECLINE,
  mcpInteraction,
  parseForm,
  readElicitComplete,
  readElicitRequest,
  validateForm,
  type FieldSpec,
  type McpAnswerInput,
} from './elicit.js';
import {
  endpointFingerprint,
  isDecisionModel,
  sameEndpoint,
  servesChatModel,
  type EndpointFingerprint,
  type EndpointReader,
} from './endpoint.js';
import { chatAgentEnv, workAgentEnv } from './env.js';
import { checkSession, selfCheck, type GuardResult } from './guard.js';
import { liveFilter } from './live-filter.js';
import {
  AgentMemoryGuard,
  isFreshHeartbeat,
  readLocalLiveWithTimeout,
  type AgentMemoryGuardOptions,
} from './memory-guard.js';
import { computeAgentMemoryBudget } from './memory-limit.js';
import {
  match as neverMatch,
  NEVER_PER_TURN_MAX,
  neverNote,
  offer as neverOffer,
  ruleText,
  type NeverOffer,
  type NeverRules,
} from './never-rules.js';
import { PageLinks } from './page-links.js';
import { appReadPdfPaths, installPdfTool, READ_PDF_WORKFLOW } from './pdf-tool.js';
import {
  BROWSER_OPEN_DENIED_NOTE,
  BROWSER_STOPPED_NOTE,
  BROWSER_TAB_REPLACED_NOTE,
  BROWSER_TYPE_DENIED_NOTE,
  browserActDeniedNote,
  isBrowserActDeniedNote,
  browserInteraction,
  browserRequest,
  decideBrowserPermission,
  decideChatPermission,
  decidePersonalPermission,
  decideWorkWebPermission,
  entriesReadIMessage,
  entriesReadMail,
  originHost,
  imessageCall,
  imessageReadCall,
  mailReadCall,
  noteAnswer,
  onlyGuardAsked,
  PERSONAL_CALLS_PER_TURN_MAX,
  pdfLaunchRow,
  planAnswer,
  planInteraction,
  readPdfLaunch,
  readPlanRequest,
  requestTarget,
  accessOf,
  causeOutcome,
  gmailCall,
  loginsCall,
  shellCommand,
  showableWhole,
  shownCut,
  targetsWebTool,
  webCall,
  webDeniedNote,
  webInteraction,
  type BrowserDecision,
  type BrowserPermissionContext,
  type BrowserRequest,
  type WebAsk,
  turnOutcome,
  updateReadsIMessage,
  updateReadsMail,
  workGmailAnswer,
  workIMessageAnswer,
  workInteraction,
  workLoginsAnswer,
  webCallShape,
  MAX_TURNS_CATEGORY,
  type PdfFacts,
  type TurnEndCause,
} from './permissions.js';
import {
  AGENT_ARGS,
  ALLOW_EDITS_SESSION_OPTION_ID,
  ALLOW_ONCE_OPTION_ID,
  ALWAYS_ALLOW_OPTION_ID,
  BROWSER_SERVER_NAME,
  BROWSER_TOOL_KEYS,
  type BrowserServerInput,
  CHAT_CONFIG_TOML,
  CHAT_REQUIREMENTS_TOML,
  CHAT_SKILL_PLUGIN,
  type ChatPromptSkills,
  type ChatWebEnv,
  chatSessionParams,
  GMAIL_SERVER_NAME,
  type GmailServerInput,
  IMESSAGE_SERVER_NAME,
  type IMessageServerInput,
  initializeParams,
  LOGINS_SERVER_NAME,
  type LoginsServerInput,
  loadSessionParams,
  NO_ACCOUNTS,
  NO_WEB,
  personalSessionParams,
  personalToolKeys,
  type PromptExtras,
  type PromptMeta,
  promptParams,
  REJECT_ONCE_OPTION_ID,
  type SessionAccounts,
  type SessionProfile,
  skillBody,
  WEB_SERVER_NAME,
  WEB_TOOL_KEYS,
  webFetchReady,
  webSearchReady,
  workBrowserGuardHookName,
  workGuardHookName,
  workGuardManifest,
  workGuardName,
  workSessionParams,
  workWebEnabled,
} from './profiles.js';
import {
  questionInteraction,
  questionReply,
  readQuestionRequest,
  type QuestionAnswerInput,
  type QuestionRequest,
} from './questions.js';
import { below, isWinPath, tempRoots, type AllowedRoot } from './roots.js';
import {
  MODEL_SELECT_MAX_MS,
  PERF_METRICS_MAX_MS,
  selectModel,
  setPerfMetrics,
  type PerfMetricsAnswer,
  type SelectAnswer,
  type SelectTarget,
} from './select-model.js';
import { applyWebResult, readWebToolResult } from './web-results.js';

export const AGENT_IDLE_STOP_MS = 600_000;
/** Chat only: a Work turn has no time limit. The time the agent compacts the conversation is not counted. */
export const CHAT_TURN_MAX_MS = 600_000;

/** The end of a Stop run: `failed` when the reply did not come or did not read. */
export type RunStop = 'stopped' | 'rejected' | 'failed' | 'not-live';

/**
 * How a Stop of a command or monitor went. `stopped`: the agent killed it, or it had already exited (its end line
 * follows); `not-live`: the conversation holds no such live task, or the agent no longer knows it; `failed`: no reply
 * in time, or an error reply.
 */
export type TaskStop = 'stopped' | 'not-live' | 'failed';

/**
 * How a Stop of a subagent ended: `stopped` (its end line follows), `not-live` (no such running helper here, or the
 * agent says it already ended or knows none), `failed` (an error reply or none in time).
 */
export type SubagentStop = 'stopped' | 'not-live' | 'failed';

/** How a message to a subagent ended; `gone` when the host holds no such running helper or the agent refused it. */
export type SubagentMessage = SubagentMessageResult | 'gone';

/**
 * How a Send now went. `sent`: the agent took the message for the running answer; `not-now`: no prompt is open (a
 * turn starting, a gap between prompts, a history op, an idle session, Chat) or the agent refused it, and nothing
 * stays in flight; `late`: no reply in time, and `late` settles true when the agent took it after all.
 */
export type SteerOutcome = 'sent' | 'not-now' | { late: Promise<boolean> };

/** Who stops a task: the user's Stop (`clientUi`: the model is told in a wake turn) or a rewind (`teardown`: no wake). */
export type TaskKillSource = 'clientUi' | 'teardown';

/**
 * How a Delete of a schedule went. `deleted`: the agent deleted it (its `scheduled_task_deleted` follows or came);
 * `gone`: the agent holds no such schedule; `failed`: no reply in time, or an error reply.
 */
export type ScheduleDelete = 'deleted' | 'gone' | 'failed';

/** The user's Delete of one schedule in flight: it holds the process, and the page reads its phase. */
interface DeleteRecord {
  phase: ScheduleDeleting;
}

/** After `session/cancel` the prompt reply must come inside this, else the agent broke the protocol. */
export const CANCEL_REPLY_MS = 5_000;
/** Chat guard: how long to wait for `server_status ready` of `mlx_web` after the session reply. */
export const MCP_READY_MS = 10_000;
export const CRASH_WINDOW_MS = 300_000;
export const CRASHES_TO_FAIL = 3;
export const MISMATCHES_TO_BLOCK = 3;
/** A select call with no answer after this shows `wait: 'model'`: a resident model answers in 1–2 ms. */
export const MODEL_WAIT_SHOW_MS = 400;
/** The idle guard's soft deadline for `_x.ai/subagent/list_running`: a miss keeps the helpers until the next timer. */
export const LIST_RUNNING_MS = 5_000;
/** The page gets a session's live facts at most once in this time: eight helpers tick four times a second in all. */
export const ACTIVITY_EVERY_MS = 1_000;
/**
 * The soft deadline of `_x.ai/task/kill`: a miss leaves the agent and its other commands alive, and the Stop fails.
 * A hard deadline would kill the process, and with it the very commands the user did not stop.
 */
export const TASK_KILL_MS = 10_000;
/** The soft deadline of `_x.ai/interject`: the agent answers at once; a miss keeps the agent and the row stays queued. */
export const STEER_MS = 5_000;
/** The soft deadline of `_x.ai/subagent/cancel`: a miss leaves the agent and the helper alive, and the Stop fails. */
export const SUBAGENT_CANCEL_MS = 10_000;
/** The soft deadline of `_x.ai/subagent/message`: a miss leaves the agent alive, and the message may have arrived. */
export const SUBAGENT_MESSAGE_MS = 10_000;
/**
 * A stopped run reads Stopping… at most this long when its drain update never comes: the agent waits 20 s for its
 * agents, and its watcher makes the run `interrupted` at 25 s.
 */
export const RUN_STOP_DRAIN_MS = 30_000;
/** A run's `state.json` is read this long after its last new revision: a burst of updates gives one read. */
export const RUN_STATE_READ_MS = 500;
/** The soft deadline of the Context panel's `_x.ai/session/info`: a miss shows the panel without the parts. */
export const CONTEXT_INFO_MS = 5_000;
/** The soft deadline of `_x.ai/commands/list` after a load: a miss keeps the static list. */
export const COMMANDS_LIST_MS = 10_000;
/** The soft deadline of the thinking level's `session/set_config_option`: a miss gives a notice, the turn goes on. */
export const EFFORT_SET_MS = 10_000;
/** Max session ids sent per `POST /v1/debug/perf-metrics` batch (matches `@mlx-node/server`). */
const PERF_METRICS_BATCH_MAX = 128;
/** Max session ids kept in `pendingPerfMetricsOff` for turn-start retry. */
const PERF_METRICS_PENDING_OFF_MAX = 1_024;
/** The soft deadline of `_x.ai/scheduler/delete`: a miss leaves the agent and the schedule alive. */
export const SCHEDULE_DELETE_MS = 10_000;
/**
 * The soft deadline of `_x.ai/session/fork`: the agent copies the session on a blocking thread, well under a second for
 * a normal one. A miss leaves the agent alive; a late reply that names the copy still lands it.
 */
export const FORK_MS = 60_000;
/** The soft deadline of the `_x.ai/recap` ack: the agent acks at once and writes the recap after. */
export const RECAP_ACK_MS = 10_000;
/** How long the host waits for the recap's line: the agent's own model call stops at 120 s at most. */
export const RECAP_WAIT_MS = 120_000;
/**
 * The soft deadline of a cold load (`session/load` and its guard) for a history op, a recap or a schedule's Delete: a
 * miss ends that one `load-slow`, the agent and its background work live on, and the late load lands as a load does.
 */
export const LOAD_SOFT_MS = ACP_TIMEOUTS['session/load'];
/**
 * The soft deadline of a turn's `session/set_model`: a switch to another model family compacts the conversation first,
 * a model call. A miss leaves the agent alive.
 */
export const MODEL_SWITCH_MS = 600_000;
/** A soft call's deadline passed. */
const MISSED = Symbol('missed');

/** The agent's name of each rewind mode. */
const REWIND_MODES: Readonly<Record<RewindMode, string>> = {
  all: 'all',
  conversation: 'conversation_only',
  files: 'files_only',
};

/** The soft deadline of a rewind's dry run: the agent reads the files it wrote and answers. */
export const REWIND_PREVIEW_MS = 20_000;

/**
 * A rewind's dry run: the files a restore to the target puts back, as the agent sent them (paths relative to the
 * folder, not yet redacted), or `refused` when the agent holds no such prompt.
 */
export type RewindPreview = { files: Array<{ path: string; state: RewindFileState }> } | { refused: true };

/** What a rewind ends with first, and the prompt it goes back to: the state before prompt `target` ran. */
export interface RewindInput {
  target: number;
  mode: RewindMode;
  /** The live commands and monitors the removed part started: stopped as `teardown` before the rewind. */
  tasks: readonly string[];
  /** The schedules the removed part made: deleted before the rewind. */
  schedules: readonly string[];
  /** The workflow runs the removed part launched that still wait or run: stopped (as the user's Stop) before it. */
  runs: readonly string[];
  /** The plan's dry run as the user confirmed it (paths as the agent sent them); none in Chat. */
  files: ReadonlyArray<{ path: string; state: RewindFileState }>;
}

/**
 * How a rewind on the host ended. `done`: the agent rewound (`restored` files put back). `partial`: it rewound, but
 * could not write the `failed` files (paths as the agent sent them) and dropped its copies of them. `changed`: a file
 * the plan showed clean, or did not show, changed outside the agent since: nothing was rewound. `tasks`: a stop or
 * delete of the removed part's work failed, and no rewind was sent. `refused`: the agent said no. `stopped`: the agent
 * exited before its reply. `failed`: the agent could not be started or loaded (`failure`).
 */
export type RewindHostEnd =
  | { outcome: 'done'; restored: number; browserCloseFailed?: true }
  | { outcome: 'partial'; restored: number; failed: string[]; browserCloseFailed?: true }
  | { outcome: 'changed' | 'tasks' | 'refused' | 'stopped' }
  | { outcome: 'failed'; failure: ChatFailureCode };

/** The fixed text of every failure code. Never agent or provider text. */
export const FAILURE_MESSAGES: Readonly<Record<ChatFailureCode, string>> = {
  'inference-stopped': 'The inference engine is not running.',
  'inference-failed': 'The inference engine did not answer.',
  'no-models': 'No model yet.',
  'agent-missing': 'The agent is not installed.',
  'agent-too-old': 'The agent needs an update.',
  'agent-incompatible': 'This agent build does not match this app.',
  'agent-protocol-error': 'The agent broke the protocol and was stopped.',
  'agent-crashed': 'The agent stopped. Your conversation is saved.',
  'agent-failed': 'The agent keeps stopping.',
  'agent-slow': 'The agent did not answer in time.',
  'agent-busy':
    'This model is new to the running agent. Finish or cancel the other answers, workflows and commands, then try again.',
  'load-slow': 'The agent is slow to open this conversation. Try again.',
  'profile-mismatch': 'The agent could not be started safely.',
  'model-unavailable': 'That model is not available.',
  'model-load-failed': 'The model did not load.',
  'cwd-invalid': 'That folder cannot be used.',
  'cwd-mismatch': 'The agent opened another folder.',
  'conversation-busy': 'An answer or a workflow is still running.',
  'engine-busy': 'The engine is busy: an answer, a workflow or a model load runs.',
  'engine-lost': 'The engine restarted. Your next message restarts the agent.',
  'slash-text': 'No such command here.',
  'attachment-refused': 'The attached files or folders were refused.',
  'pictures-full': 'This chat has too many pictures to keep. Start a new chat to send more.',
  'keychain-unavailable': 'The Keychain cannot be reached. Keys cannot be saved.',
  'skill-bundle-corrupt': "The app's skill files are damaged. Reinstall the app.",
};

/** The agent's words on a model it could not use, cut at {@link NOTICE_TEXT_CHARS} with `…`. */
function cutReason(reason: string): string {
  const cut = truncateField(reason.trim(), NOTICE_TEXT_CHARS);
  return cut.truncated ? `${cut.text}…` : cut.text;
}

export function chatFailure(code: ChatFailureCode): ChatFailure {
  return { code, message: FAILURE_MESSAGES[code] };
}

/** A typed failure of a host call. Its message is the fixed text of its code. */
export class AgentHostError extends Error {
  readonly code: ChatFailureCode;

  constructor(code: ChatFailureCode) {
    super(FAILURE_MESSAGES[code]);
    this.code = code;
    this.name = 'AgentHostError';
  }
}

/** An interaction answer that names no open interaction, or an option it did not offer. */
export class InteractionError extends Error {
  readonly kind: 'not-found' | 'not-offered';

  constructor(kind: 'not-found' | 'not-offered') {
    super(kind === 'not-found' ? 'No such request.' : 'That option was not offered.');
    this.kind = kind;
    this.name = 'InteractionError';
  }
}

/** How to start the agent: the resolved binary with {@link AGENT_ARGS}, or a test command (no version check). */
export interface AgentLaunch {
  command: string;
  args: readonly string[];
  /** Added to the spawn env (tests only). */
  env?: Readonly<Record<string, string>>;
  source: string;
  tag: string | null;
  /** False for an env or repo build, which has no release tag. */
  versionVerified: boolean;
}

export type LaunchResolution = AgentLaunch | { failure: 'agent-missing' | 'agent-too-old' };

/** The binary probe → a launch: a managed or bundled binary below the minimum release is too old. */
export function launchFromProbe(probe: AgentInstallProbe): LaunchResolution {
  if (probe.source === 'none' || probe.path === undefined) {
    const old =
      (probe.managedTag !== undefined && compareReleaseTags(probe.managedTag, MLX_AGENT_MIN_RELEASE) < 0) ||
      (probe.bundledTag !== undefined && compareReleaseTags(probe.bundledTag, MLX_AGENT_MIN_RELEASE) < 0);
    return { failure: old ? 'agent-too-old' : 'agent-missing' };
  }
  if (probe.source === 'env' || probe.source === 'vendored') {
    return { command: probe.path, args: AGENT_ARGS, source: probe.source, tag: null, versionVerified: false };
  }
  const tag = probe.effectiveTag ?? null;
  if (tag === null || compareReleaseTags(tag, MLX_AGENT_MIN_RELEASE) < 0) return { failure: 'agent-too-old' };
  return { command: probe.path, args: AGENT_ARGS, source: probe.source, tag, versionVerified: true };
}

/** An agent's sign-in card waits this long for Fill once or Deny, then closes as not answered. */
export const LOGIN_ASK_MS = 4 * 60_000;

export interface HostTimings {
  idleStopMs: number;
  chatTurnMaxMs: number;
  cancelReplyMs: number;
  mcpReadyMs: number;
  stopEofMs: number;
  stopTermMs: number;
  crashWindowMs: number;
  /** The ceiling of the model select call (the whole load). */
  modelSelectMaxMs: number;
  modelWaitShowMs: number;
  listRunningMs: number;
  activityEveryMs: number;
  /** The soft deadline of `_x.ai/task/kill`. */
  taskKillMs: number;
  /** The soft deadline of `_x.ai/interject`. */
  steerMs: number;
  /** The soft deadline of `_x.ai/subagent/cancel`. */
  subagentCancelMs: number;
  /** The soft deadline of `_x.ai/subagent/message`. */
  subagentMessageMs: number;
  /** {@link RUN_STOP_DRAIN_MS}. */
  stopDrainMs: number;
  /** {@link RUN_STATE_READ_MS}. */
  runStateMs: number;
  /** The soft deadline of the Context panel's `_x.ai/session/info`. */
  contextInfoMs: number;
  /** The soft deadline of `_x.ai/commands/list`. */
  commandsListMs: number;
  /** The soft deadline of the thinking level's `session/set_config_option`. */
  effortSetMs: number;
  /** The ceiling of a `POST /v1/debug/perf-metrics` sync call. */
  perfMetricsMs: number;
  /** The soft deadline of `_x.ai/scheduler/delete`. */
  scheduleDeleteMs: number;
  /** The soft deadline of `_x.ai/session/fork`. */
  forkMs: number;
  /** The soft deadline of a rewind's dry run (`_x.ai/rewind/execute`, `force: false`). */
  rewindPreviewMs: number;
  /** The soft deadline of the `_x.ai/recap` ack. */
  recapAckMs: number;
  /** How long a recap may take before the wait ends with `none`. */
  recapMs: number;
  /** {@link LOAD_SOFT_MS}. */
  loadSoftMs: number;
  /** {@link MODEL_SWITCH_MS}. */
  modelSwitchMs: number;
  /** {@link LOGIN_ASK_MS}. */
  loginAskMs: number;
}

const DEFAULT_TIMINGS: HostTimings = {
  idleStopMs: AGENT_IDLE_STOP_MS,
  chatTurnMaxMs: CHAT_TURN_MAX_MS,
  cancelReplyMs: CANCEL_REPLY_MS,
  mcpReadyMs: MCP_READY_MS,
  stopEofMs: 1_500,
  stopTermMs: 1_000,
  crashWindowMs: CRASH_WINDOW_MS,
  modelSelectMaxMs: MODEL_SELECT_MAX_MS,
  modelWaitShowMs: MODEL_WAIT_SHOW_MS,
  listRunningMs: LIST_RUNNING_MS,
  activityEveryMs: ACTIVITY_EVERY_MS,
  taskKillMs: TASK_KILL_MS,
  steerMs: STEER_MS,
  subagentCancelMs: SUBAGENT_CANCEL_MS,
  subagentMessageMs: SUBAGENT_MESSAGE_MS,
  stopDrainMs: RUN_STOP_DRAIN_MS,
  runStateMs: RUN_STATE_READ_MS,
  contextInfoMs: CONTEXT_INFO_MS,
  commandsListMs: COMMANDS_LIST_MS,
  effortSetMs: EFFORT_SET_MS,
  perfMetricsMs: PERF_METRICS_MAX_MS,
  scheduleDeleteMs: SCHEDULE_DELETE_MS,
  forkMs: FORK_MS,
  rewindPreviewMs: REWIND_PREVIEW_MS,
  recapAckMs: RECAP_ACK_MS,
  recapMs: RECAP_WAIT_MS,
  loadSoftMs: LOAD_SOFT_MS,
  modelSwitchMs: MODEL_SWITCH_MS,
  loginAskMs: LOGIN_ASK_MS,
};

export interface TurnResult {
  turnId: string;
  /** Unset when the turn failed before the prompt reached the agent. */
  outcome?: TurnOutcome;
  failure?: ChatFailure;
  /** The turn ended before `session/prompt` was written to the agent. */
  unsent?: true;
  /** Work, an `output-limit` end: length stops in a row with no tool call between. */
  lengthStops?: number;
  /** Automatic continues sent in this turn; set when one was sent. */
  continues?: number;
  /** Work, an `output-limit` end: why no automatic continue was sent. */
  noContinue?: NoContinue;
  /** What the host recorded after the model's length reply. */
  late?: TurnEndCause;
  /** The agent could not use the conversation's model during this turn (live only). */
  model?: ModelSwitch;
  /** From the last `session/prompt` reply when it ended on the model's own answer, each set only when the reply had it. */
  promptId?: string;
  totalTokens?: number;
  inputTokens?: number;
  outputTokens?: number;
  /** Set for a wake turn only: what started it. */
  wake?: WakeStart;
  /** Personal, a turn with an `outputSchema`: the value the agent checked against it; unset when it gave none. */
  value?: unknown;
  /** Personal, a run: `agentProfile.maxTurns` ended the turn. */
  stepsSpent?: true;
}

/**
 * What a background run of Personal sees of its session; no listener of the host hears of it. All are called in the
 * order the agent sent them.
 */
export interface RunTap {
  onUpdate(line: UpdateLine): void;
  onWebResult(result: WebResult): void;
  /** A call was allowed: the tool's name without its server. */
  onStep(tool: string): void;
}

/** What makes a session a background run. It is never loaded again: it ends with its agent process. */
export interface RunStart {
  runId: string;
  /** The whole system prompt. */
  system: string;
  /** The one thing beside its job's data that the run reads: the session gets a server for that and for nothing else. */
  reads: JobReads;
  maxTurns: number;
  tap: RunTap;
}

/** The hidden block of a message of the thread, and the addresses it lets `web_fetch` open. */
export interface NowNote {
  text: string;
  addresses: readonly string[];
}

export interface TurnOptions {
  /** Work: the first prompt names plan mode. */
  plan?: boolean;
  /** Read in the tick the prompt would go: false ends the turn unsent, with no outcome. */
  sendable?: () => boolean;
  /** Chat and Work: the hidden note of a view event, on the turn's first prompt only. */
  uiNote?: string;
  /** Personal, the thread: made in the tick the prompt goes. */
  nowNote?: () => NowNote | null;
  /** Personal, the thread: what the user typed of the message, and whether text of somebody else was pasted in it. */
  typed?: { words: string; hasPasted: boolean };
  /** Personal, a run: what the turn must end with. */
  outputSchema?: Record<string, unknown>;
}

/**
 * What started a wake turn. `finished`: a command, a subagent or a workflow run that ended. `event`: a monitor that
 * runs on, or the run of a schedule that goes on. `other`: the agent itself, as for the next round of a goal.
 */
export type WakeStart = 'finished' | 'event' | 'other';

/**
 * Why a Work turn that ended `output-limit` was not continued: a second length stop with no tool call between, the
 * user's Stop, the engine's endpoint file gone, the agent gone, or the host stale (the engine's address or token
 * changed).
 */
export type NoContinue = 'second-length' | 'stop' | 'endpoint' | 'agent-exit' | 'host-stale';

export interface AgentHostListener {
  onState?(state: AgentModeState): void;
  /** A live update line that passed the live filter, for the transcript reducer. */
  onUpdate?(sessionId: string, line: UpdateLine): void;
  onTitle?(sessionId: string, title: string): void;
  /** The agent switched the model during a turn; `ConversationInfo.modelId` follows. */
  onModel?(sessionId: string, modelId: string): void;
  /** A compaction of the conversation started or changed (its state) or ended (null; `end` for a manual run). */
  onCompaction?(sessionId: string, compaction: CompactionState | null, end?: CompactOutcome): void;
  /** The agent started waiting on a batch of hooks (its state) or stopped (null). */
  onHookRun?(sessionId: string, hookRun: HookRunState | null): void;
  /** A recap the user asked for started (its state) or ended (null, with how). */
  onRecap?(sessionId: string, recap: RecapState | null, end?: RecapEnd): void;
  /** The typed turn, or the wake turn the agent started itself (`origin: 'wake'`); null when neither runs. */
  onTurn?(sessionId: string, turn: TurnState | null): void;
  /** Work: the session's live workflow runs changed. */
  onRuns?(sessionId: string, runs: RunView[]): void;
  /** Work: a run's `state.json`, read after its new revisions: its history and step details for the page. */
  onRunState?(sessionId: string, state: RunState, fileTs: number): void;
  /** Work: a helper, a command or monitor, or a schedule of the session started or ended. */
  onWork?(sessionId: string): void;
  /** Work: the session's live facts changed (a helper's progress); at most once per {@link ACTIVITY_EVERY_MS}. */
  onActivity?(sessionId: string, live: LiveActivity): void;
  /** Work: an Agent view of a window got ops, or the stored list at its agent's end. */
  onAgentEntries?(sessionId: string, event: AgentEntriesEvent): void;
  onTurnEnd?(sessionId: string, result: TurnResult): void;
  /** Work: the agent process exited while a wake of the session was due: that wake never comes, and no turn ended. */
  onWakeDropped?(sessionId: string): void;
  /** Work: the automatic `continue` after a length stop was written to the agent; `n` counts them in the turn. */
  onAutoContinue?(sessionId: string, n: number): void;
  onInteraction?(sessionId: string, interaction: Interaction): void;
  onInteractionClosed?(sessionId: string, id: string, reason: 'answered' | 'cancelled' | 'expired'): void;
  /** Work: an MCP card closed, by any way: what its history line holds (never a typed value). */
  onMcpClosed?(sessionId: string, line: McpClosed): void;
  /** Work: the server of a page the user opened from a link card says it is done; `server`: its own name. */
  onMcpDone?(sessionId: string, server: string): void;
  /** These sessions are no longer loaded in a running process. */
  onCold?(sessionIds: string[]): void;
  /** A parsed `mlx_web` result of a turn. */
  onWebResult?(sessionId: string, result: WebResult): void;
  /** Work: a provider key appeared in tool output. */
  onNotice?(sessionId: string, notice: ConversationNotice): void;
  /** Every notice of this code is gone (a later thinking-level set succeeded). */
  onNoticeCleared?(sessionId: string, code: ConversationNotice['code']): void;
  /** Work: a session passed its guard after `session/new` or `session/load`. */
  onSessionReady?(sessionId: string): void;
  /** The commands the loaded session may send changed (the agent's push, or the pull after a load); null: it exited. */
  onCommands?(sessionId: string, commands: CommandView[] | null): void;
  /** A fork whose reply came after its soft deadline made `copyId` of `sessionId`. */
  onForkLanded?(sessionId: string, copyId: string): void;
  /** A fork whose reply missed its soft deadline later settled without producing a copy (error or exit). */
  onForkFailed?(sessionId: string): void;
  /**
   * Work: Auto or Bypass allows this call. The history line is written before the agent gets the answer; false (not
   * written) asks the mode again, and the request is decided under it.
   */
  onModeAllowed?(sessionId: string, mark: AllowedMark): Promise<boolean>;
  /** Work: the call whose history line was written gets `allow-once` now, in this tick. */
  onModeMarked?(sessionId: string, mark: AllowedMark): void;
  /** Work: the call whose history line was written gets no allow (Stop, the mode moved, Auto's late checks). */
  onModeWithdrawn?(sessionId: string, mark: AllowedMark): void;
  /** Work: a never-allow rule denied a call with no card; `noted`: the agent got the rule's note and goes on. */
  onRuleDenied?(sessionId: string, denied: RuleDeny): void;
  /** The user did not allow a web call of a conversation that read mail; the agent got `note` and goes on. */
  onWebDenied?(sessionId: string, note: string): void;
}

export interface AgentHostOptions {
  mode: ChatMode;
  paths: ChatPaths;
  resolveLaunch: () => LaunchResolution;
  readEndpoint: EndpointReader;
  providers: ProviderSource;
  clientVersion: string;
  /**
   * The verified help and web skills. Chat: assembled per session with the About block (`chatPrompt`). Personal: the
   * thread's prompt has the web rules, while a provider is set.
   */
  chatSkills?: ChatPromptSkills;
  /** The machine facts of the About block; read from `node:os` once when absent. */
  machine?: MachineFacts;
  /** How the agent starts `mlx_web` for Chat and Work sessions. */
  webServer?: { command: string; script: string };
  /** Gmail: whether a session of this mode gets `mlx_gmail`, its token file, and a fresh token before a start. */
  gmail?: GmailSource;
  /** How the agent starts `mlx_gmail` (the app's Node and the server script). */
  gmailServer?: { command: string; script: string };
  /** iMessage: whether a session of this mode gets `mlx_imessage`, its endpoint, and a fresh probe before a start. */
  imessage?: IMessageSource;
  /** How the agent starts `mlx_imessage` (the app's Node and the server script). */
  imessageServer?: { command: string; script: string };
  /** GitHub: only sessions of Personal get `mlx_github`. */
  github?: GithubSource;
  /** How the agent starts `mlx_github` (the app's Node and the server script). */
  githubServer?: { command: string; script: string };
  /** Returns true when `sessionId` is an external remote-control conversation that must never attach private tools. */
  isIsolatedExternal?: (sessionId: string) => boolean;
  /** The desktop app's agent tabs: every session gets `mlx_browser` while its endpoint is up. */
  browser?: BrowserSource;
  /** How the agent starts `mlx_browser` (the app's Node and the server script). */
  browserServer?: { command: string; script: string };
  /** Whether a model takes images: a session that starts on it gets `browser_screenshot` and the Work picture rules. */
  modelImages?: (modelId: string) => Promise<boolean>;
  /** Sign-in: whether a session gets `mlx_logins`, its endpoint and key, and the switch read before a start. */
  logins?: LoginsSource;
  /** How the agent starts `mlx_logins` (the app's Node and the server script). */
  loginsServer?: { command: string; script: string };
  /**
   * Personal: its prompts, its hidden block, the check of a web call, and the keys of `mlx_personal`. Undefined until
   * the rest of Personal is there: no session starts before that.
   */
  personal?: () => PersonalAgentSource | undefined;
  /** How the agent starts `mlx_personal` (the app's Node and the server script). */
  personalServer?: { command: string; script: string };
  extraCaCerts?: string;
  /** Work: the Control Panel's environment. */
  baseEnv?: NodeJS.ProcessEnv;
  /** Work: the login shell's `PATH`, read once at host start (`resolveLoginPath`); a start waits for it. */
  loginPath?: Promise<string | null>;
  /** Work: whether the user's Claude Code setup loads, read at each start; on when absent. */
  claudeCode?: () => boolean;
  /** The Max output tokens setting, read at each start. */
  maxAnswerTokens: () => number;
  /** The Auto-compact setting, read at each start; every model on Auto when absent. */
  autoCompactTokens?: () => AutoCompactLimits;
  /** `GROK_HOME` of the Work agent: the runtime's agent home. Every other mode's is `paths.chatAgent`. */
  agentHome: string;
  /** The folder the agent stores a session in, as the sessions reader finds it; null when it finds none. */
  sessionDir?: (sessionId: string) => string | null;
  /** The user's home: Work's folder rule, and the About block's `~`. */
  homeDir?: string;
  /** Work: the folder rule, applied again right before `session/new` and `session/load`. */
  checkCwd?: (path: string) => Promise<WorkFolderCheck>;
  /** Redaction needles for the cards: provider keys (current and retired) and the inference token. */
  needles?: () => string[];
  /** Work: the permission mode of a session, read in the tick that acts. Without it every request is a card. */
  permission?: { modeOf(sessionId: string): PermissionMode; watched(): boolean };
  /** Whether opt-in `/perf-metrics` profiling is currently active for `sessionId`. */
  perfMetricsOf?: (sessionId: string) => boolean;
  /** Work: the temp roots Auto covers beside the Work folder; none by default. */
  tempRoots?: readonly AllowedRoot[];
  /** Work: the never-allow rules of the Work folders; without them no rule is checked and no card offers one. */
  never?: NeverRules;
  /** Work: what a `read-pdf` launch's `pdf` is, read for the session that asks; null when it is no PDF of the app. */
  pdfFacts?: (sessionId: string, pdf: string) => Promise<PdfFacts | null>;
  /** Work: whose files "yours" means in a temp root; default the process uid. */
  uid?: number;
  /** Work: the login name, for the private-folder names of a temp root; default the process user. */
  login?: string;
  /** Work: real paths of the folders the Work folder rule refuses (app and agent data). */
  refused?: readonly string[];
  /** Work: reads local-only inference telemetry (never remote-engine) for memory budgeting and watchdog checks. */
  readLocalLive?: () => Promise<RuntimeLive | null>;
  /**
   * Work: subprocess memory watchdog (enabled by default in Work mode when `proc.pid` is present). Pass `false` to
   * disable or a factory function to inject a custom instance in tests.
   */
  memoryGuard?: boolean | ((options: AgentMemoryGuardOptions) => AgentMemoryGuard);
  username?: string;
  now?: () => number;
  spawn?: SpawnAgent;
  timings?: Partial<HostTimings>;
  listener?: AgentHostListener;
}

/** What an agent's sign-in card shows; the host adds its id, kind, call id and time. */
export type LoginAsk = Omit<LoginInteraction, 'id' | 'kind' | 'toolCallId' | 'openedAt' | 'from'>;

/** How a sign-in card ended: Fill once, Deny, closed with no answer, or not opened (the turn's cap). */
export type LoginAskAnswer = 'fill' | 'deny' | 'closed' | 'too_many';

/** An MCP card that closed: the server's own name, the request's mode, and how it ended. */
export interface McpClosed {
  server: string;
  mode: Extract<PermissionMark, { kind: 'mcp' }>['mode'];
  outcome: Extract<PermissionMark, { kind: 'mcp' }>['outcome'];
}

/** Who a request is answered for: the typed turn, a live workflow run, the wake turn, or a live standalone helper. */
type Owner =
  | { kind: 'turn'; turn: TurnRecord }
  | { kind: 'run'; runId: string }
  | { kind: 'wake'; wake: WakeRecord }
  | { kind: 'helper'; childId: string };

interface OpenInteraction {
  interaction: Interaction;
  /** Answers the agent's request with this JSON-RPC result. */
  settle: (result: unknown) => void;
  /** The result that withdraws the request. */
  withdrawn: unknown;
  owner: Owner;
  /** The session whose call this is: the requester (a helper) or the session itself. */
  callSession: string;
  /** The agent's own tool call id, as its `interaction_resolved` names it. */
  callId: string;
  /** The call can go on after it reports its end ({@link staysBehind}). */
  stays: boolean;
}

/** A turn the agent started with no prompt open: from its first content update to its `turn_completed`. */
interface WakeRecord {
  turnId: string;
  startedAt: number;
  phase: 'running' | 'cancelling';
  /** Set when cancelled/stopped/interrupted so a late steer ack cannot add URLs to the ledger. */
  cancelled?: true;
  /** The run whose wake the host took this one for; null for any other wake. */
  runId: string | null;
  /** The prompt id the host expects for it; its `turn_completed` names the real one. */
  promptId: string | null;
}

/**
 * A run's wake the agent queued and has not started (grok `run_loop.rs` `WorkflowCompletionTurn`). The agent queues
 * one at a time: while it is queued or runs, another run's end gets none, and that wake's turn reports it.
 */
interface RunWake {
  runId: string;
  /** The run's newest revision: the agent names the wake by the revision its last update had. */
  revision: number;
  /** The agent's stamp of the update that made the run reportable; null when its line had none. */
  since: number | null;
  /** A command's or helper's wake was due before it: the agent starts that one first. */
  behind: boolean;
}

/** Calls Auto allowed for an owner since the user's last allow; `approvalEpoch` goes up at each allow by the user. */
interface ApprovalCount {
  approvals: number;
  approvalEpoch: number;
}

type AllowedMark = Extract<PermissionMark, { kind: 'allowed' }>;

/** A call denied with a note: what its history line and its mark hold. `child`: the helper session that asked. */
export interface NoteDeny {
  toolCallId: string;
  access: PermissionInteraction['access'];
  /** The card as it showed, `options: []`. */
  card: PermissionInteraction;
  child?: string;
}

/**
 * A call a never-allow rule denied, or "Never allow" on its card: the rule (null when the folder already holds the most
 * rules), the words its note named, and whether the agent got that note (a plain deny ends the answer).
 */
export interface RuleDeny extends Omit<NoteDeny, 'card'> {
  /** The card as it showed or would have shown, `options: []`; null for a command too long to show. */
  card: PermissionInteraction | null;
  ruleId: string | null;
  words: string;
  noted: boolean;
}

/** An operation on a conversation's history that runs with no turn. */
export type HistoryOp = 'rewind' | 'compact' | 'fork';

/** A history op in flight. `sent`: its request went to the agent. `stopping`: the user pressed Stop. */
interface OpRecord {
  kind: HistoryOp;
  sent: boolean;
  stopping: boolean;
}

/** A session loaded in the running process and past its guard, or the code of the guard that refused it. */
type Loaded = { running: Running } | { refused: ChatFailureCode };

/** A `createSession` from its start of the process to its guard's end: it holds the process, as a turn does. */
interface CreateRecord {
  readonly create: true;
  /** Personal: the session is for a background run. */
  readonly run: boolean;
  /** Personal: the session was asked for with a server of the user's accounts. */
  hadAccounts?: boolean;
}

/**
 * The agent's copy of the engine's model list, in its home. The agent takes one under 300 s old as it is when the
 * engine's address and token are the same, so a start after a refresh would miss the new model.
 */
const AGENT_MODELS_CACHE = 'models_cache.json';
/**
 * Personal: how often a model call is tried that fails or comes back empty. With the agent's own 15 the user waits five
 * minutes for a model that has no answer.
 */
const PERSONAL_MODEL_TRIES = 3;

function listsModel(running: Running, modelId: string): boolean {
  return running.models.some((m) => m.modelId === modelId);
}

/** What asks to start or load: on a stale process it does not count as work in flight. */
type Caller = TurnRecord | OpRecord | RecapWait | DeleteRecord | CreateRecord;

/** A request whose mode changed during a wait: it is decided again under the mode it has now. */
const MOVED: unique symbol = Symbol('moved');
const MODE_ROUNDS = 8;
const ALLOW_ONCE_ANSWER = { outcome: { outcome: 'selected', optionId: ALLOW_ONCE_OPTION_ID } };

const PERMISSION_CANCELLED = { outcome: { outcome: 'cancelled' } };
const PLAN_CANCELLED = { outcome: 'cancelled' };
/** The agent reads it as "no answer: go on with your best judgment". */
const QUESTION_CANCELLED = { outcome: 'cancelled' };
/** Question calls one answer may make; the next is answered "no answer" with no card. */
export const ASKS_PER_TURN_MAX = 3;
/** Sign-in cards one answer, wake turn or run may open; the next is answered `too_many` with no card. */
export const LOGIN_ASKS_PER_TURN_MAX = 4;
const LOGIN_FILL = { login: 'fill' } as const;
const LOGIN_DENY = { login: 'deny' } as const;
/** Every way a sign-in card closes with no answer: Stop, the turn's end, the session going, no window, its time. */
const LOGIN_WITHDRAWN = { login: 'closed' } as const;
/** The model's reason on a sign-in card, in characters. */
const LOGIN_QUOTE_MAX = 200;
/** Opened link requests a session keeps waiting for their server's "done". */
const LINKS_OPENED_MAX = 32;
/** Work: single-use `mlx_web` consent grants kept in a session's gate file (`MLX_WEB_GATE`). */
const GATE_GRANTS_MAX = 64;
/** Work: bounds on subagent transcript scanning when restoring mail-read state on reload or rewind. */
const SUBAGENT_MAIL_SCAN_MAX = 64;
const SUBAGENT_MAIL_SCAN_DEPTH = 4;

/** Work: a single-use `MLX_WEB_GATE` grant tracked in memory alongside the tool call and owner that created it. */
interface TrackedGateGrant extends WebGateGrant {
  callId: string;
  owner: Owner;
}

interface TurnRecord {
  turnId: string;
  phase: TurnState['phase'];
  startedAt: number;
  wait: TurnState['wait'];
  /** The model select call in flight. */
  select: AbortController | null;
  recorded: TurnEndCause | null;
  /** Set when cancelled/stopped/interrupted so a late steer ack cannot add URLs to the ledger. */
  cancelled?: true;
  /** The agent's `model_auto_switched` during this turn. */
  model: ModelSwitch | null;
  /** Calls allowed in this turn since the user's last allow; Auto counts a call at its decision. */
  approvals: number;
  /** Chat: `mlx_gmail` calls approved in this turn, apart from `approvals`. */
  gmailApprovals: number;
  /** Chat: `mlx_imessage` calls approved in this turn, apart from `approvals`. */
  imessageApprovals: number;
  /** Personal: permission requests of this turn, and those that reached no tool of the session. */
  calls: number;
  refusals: number;
  /** Goes up at each allow by the user: a count given back after it would be counted twice. */
  approvalEpoch: number;
  /** Chat and the thread of Personal. */
  capTimer: ReturnType<typeof setTimeout> | null;
  /** Chat only: the cap's time left when `capTimer` was armed at `capFrom`, or since a compaction paused it. */
  capLeft: number | null;
  capFrom: number;
  /** Chat only: browser waits on the user (an open browser card, a call held while the user has the tab). */
  capHolds: number;
  graceTimer: ReturnType<typeof setTimeout> | null;
  /** Ends the turn before the prompt was sent (cancel during start). */
  abort: ((result: TurnResult) => void) | null;
  /** Work: a length reply came and no prompt is in flight; the host decides whether to continue. */
  between: boolean;
  /** Wakes the wait for the agent's end line between two prompts. */
  gap: (() => void) | null;
  /** A live tool call of the session since the last prompt was written. */
  toolSeen: boolean;
  /** The agent's `turn_completed` of the last prompt arrived. */
  endSeen: boolean;
  /** The last `session/prompt` written: its client and request id. */
  prompt: { client: AcpClient; id: number } | null;
  /** Length stops in a row with no tool call between. */
  lengthStops: number;
  /** Automatic continues sent. */
  continues: number;
  /** Work: the prompt is a typed `/workflow pause|resume|stop <name>`. */
  runCommand: ReturnType<typeof workflowCommand>;
}

/** One owner's browser answers: calls decided, each site the user allowed or refused, and whether MAIN stopped it. */
interface BrowserOwnerState {
  approvals: number;
  origins: Map<string, 'allow' | 'deny'>;
  /** The agent-bar Stop or the tab's close hit the owner: its browser requests are refused, with no card. */
  stopped: boolean;
  /** Optional broker stop reason (e.g. `TAB_CLOSED_REASON`), propagated to live and newly-spawned helpers. */
  stopReason?: string | null;
}

/** Standalone (non-workflow) helper ownership record: its spawning turn/wake (null for scheduled runs) and stop state. */
interface HelperOwnerRecord {
  childId: string;
  turn: TurnRecord | null;
  wake: WakeRecord | null;
  cancelled: boolean;
  /** True only when `browserOwners`/broker stop came solely from inheriting a parent turn/wake stop, never an explicit agent-bar Stop. */
  inheritedParentStop?: boolean;
}

/** A browser card: the call it covers, the owner id its grant names, and the site it covers. */
interface BrowserAsk {
  call: BrowserCall;
  owner: string;
  origin: string;
  /** A click, type or press: the agent tab it acts on, as the card opened; null when none was known. */
  tab: number | null;
  /** A click or type: its ref as the card showed it; null for any other call, or a ref no list showed. */
  seen: RefSeen | null;
  /** The request's tool call id: the grant an allow mints is bound to it. */
  toolCallId: string;
  /** The request: the move to Bypass writes its history line as for a new one. */
  req: PermissionRequest;
}

/** A workflow run the host holds; one object from its first `active` until it leaves the ended list. */
interface RunRecord {
  name: string;
  status: string;
  stopping: boolean;
  /** Who sent the stop in flight. */
  stopBy: 'you' | 'engine' | null;
  stopTimer: ReturnType<typeof setTimeout> | null;
  by: RunBy | null;
  /** The pause or stop of a `workflow` call of the main agent that names this run and has not ended. */
  toolVerb: 'stop' | 'pause' | null;
}

interface HostSession {
  id: string;
  cwd: string;
  modelId: string;
  /** Personal: the session is one background run; null for the thread and in the other modes. */
  run: RunStart | null;
  /** The key of this session's `mlx_personal`; revoked when the session goes, loads again, or the agent exits. */
  personalKey: string | null;
  /** The guard passed in this process. */
  guarded: boolean;
  /** Loaded in the running process. */
  hot: boolean;
  /** `session/new` replied and its guard is still running: no prompt, rename or model change yet. */
  creating: boolean;
  /** The one `session/load` and guard in flight; later turns wait for it. */
  loading: Promise<GuardResult> | null;
  /** The `session/load` of a soft load while it has no reply: a turn that waits on it gives it the hard deadline. */
  loadCall: { client: AcpClient; id: number } | null;
  /** A turn waits on the load in flight: a soft `session/load` sent after that gets the hard deadline as it goes. */
  loadHard: boolean;
  ledger: AddressLedger;
  /** Bumped on `rebuildLedger` so a late steer ack from before a rewind cannot pollute the rewound ledger. */
  ledgerEpoch: number;
  /** Where the host keeps the session's address ledger for its `mlx_web` server. */
  ledgerFile: string | null;
  /** The last write of `ledgerFile` failed: the file may miss members, so the next permission request writes it. */
  ledgerDirty: boolean;
  /** Personal: the addresses of the ledger that came from a page. */
  links: PageLinks;
  /**
   * Personal: the session holds text of somebody else: a page, a search result, a file or a pasted part. It stays before
   * the model, so this stays true until the session ends.
   */
  hasRead: boolean;
  /** Work: per-session fail-closed consent gate file read by `mlx_web` (`MLX_WEB_GATE`). */
  gateFile: string | null;
  /** Work: single-use grants written to `gateFile` while Gmail web consent is active. */
  gateGrants: TrackedGateGrant[];
  /** The `mlx_web` keys this session's server was started with: a key failure it reports is about these keys. */
  web: ChatWebEnv;
  /** The session was started or loaded with `mlx_gmail`: its calls are allowed with no card. */
  gmail: boolean;
  /** The accounts it was told of then. */
  gmailAccounts: readonly string[];
  /** The key of this session's `mlx_gmail`; revoked when the session goes, loads again, or the agent exits. */
  gmailKey: string | null;
  /** The session was started or loaded with `mlx_imessage`: its calls are allowed with no card. */
  imessage: boolean;
  /** The key of this session's `mlx_imessage`; revoked when the session goes, loads again, or the agent exits. */
  imessageKey: string | null;
  /** Personal: the session was started or loaded with `mlx_github`. */
  github: boolean;
  /** The key of this session's `mlx_github`; revoked when the session goes, loads again, or the agent exits. */
  githubKey: string | null;
  /** The session was started or loaded with `mlx_logins`: its calls are allowed with no card. */
  logins: boolean;
  /** The key of this session's `mlx_logins`; revoked when the session goes, loads again, or the agent exits. */
  loginKey: string | null;
  /**
   * A paired peer had the last say: it started the newest typed turn, or sent text into the running answer or to a
   * subagent since, or its Compact, Recap, Rewind or schedule Delete loaded the session. Until a turn from this device
   * starts, `mlx_logins` starts no 1Password read for the session ({@link peerLed}).
   */
  peerLed: boolean;
  /** Per owner, what aborts its `fill_login` calls ({@link AgentHost.loginStop}); aborted and dropped as it ends. */
  loginStops: Array<{ owner: Owner; stop: AbortController }>;
  /** Chat: Gmail search or read results are in the session's context (this run, or its entries on disk). */
  mailRead: boolean;
  /** Chat and Work: iMessage list, history, or search results are in the session's context (this run, or its entries on disk). */
  imessageRead: boolean;
  /** External remote-control session: never attach private host account tools (`mlx_gmail`, `mlx_imessage`, `mlx_browser`, `mlx_logins`). */
  isolatedExternal: boolean;
  /** The session was started or loaded with `mlx_browser`. */
  browser: boolean;
  /** Whether the session's `mlx_browser` was started with image capability (`MLX_BROWSER_IMAGES`). */
  browserImages: boolean;
  /**
   * The session's current model differs in vision capability from `browserImages`: needs a soft idle restart once no
   * workflow waits to resume and no schedule is active (never sets hard `this.stale`).
   */
  browserImagesStale: boolean;
  /** The key of this session's `mlx_browser`; revoked when the session goes, loads again, or the agent exits. */
  browserKey: string | null;
  /** Per owner id, until the owner ends: browser calls decided (Chat's cap) and the sites the user answered. */
  browserOwners: Map<string, BrowserOwnerState>;
  /** Standalone (non-workflow) helpers tracked as owners, keyed by child session id, until they settle. */
  helperOwners: Map<string, HelperOwnerRecord>;
  /** Work: in-flight `stopSubagent` calls per helper attempt (`subagentId`), coalesced so overlapping Stops send one RPC. */
  stoppingHelpers: Map<string, Promise<SubagentStop>>;
  /** Count of in-flight `setModel` RPC sequences (`session/set_model` + `_x.ai/session/info`): holds off idle/soft-stale retirement. */
  switchingModel: number;
  /** Work: in-flight `rewindPreview` callers (`ensureLoaded` + dry run), holding the process without setting `session.op`. */
  previews: Set<OpRecord>;
  turn: TurnRecord | null;
  interactions: Map<string, OpenInteraction>;
  /** Work: providers whose key was already reported printed in this session. */
  printed: Set<ProviderId>;
  /** Work: runs whose last `workflow_updated` is `active`, by run id. */
  runs: Map<string, RunRecord>;
  /** Work: the newest {@link ENDED_RUNS_KEPT} runs that left `active` in this process, oldest first. */
  endedRuns: Map<string, RunRecord>;
  /** Every run of this process by id: its name. */
  runNames: Map<string, string>;
  /** The main agent's `workflow` calls that have not ended, by tool call id. */
  runCalls: Map<string, { verb: 'stop' | 'pause' | null; runId: string | null }>;
  /** The highest `workflow_updated` revision seen per run: a lower one changes nothing. */
  revisions: Map<string, number>;
  wake: WakeRecord | null;
  /**
   * A wake the agent will start and has not started yet: a command, monitor or helper ended with `will_wake`. A stale
   * restart now would drop the wake, so it waits for the wake's end (or the idle stop when the agent sends none).
   */
  wakeDue: WakeDue | null;
  /** The run wake the agent queued; held the same way, and it names the wake row before its `turn_completed` does. */
  runWake: RunWake | null;
  /** Work: the schedule behind each ended subagent whose wake has not ended yet, by subagent id. */
  scheduledRuns: Map<string, string>;
  /** Work: the pending `state.json` read of each run, by run id. */
  runStateTimers: Map<string, ReturnType<typeof setTimeout>>;
  /** Work: the helpers, commands, monitors and schedules that run in the process now. */
  tracker: ActivityTracker;
  /** The live facts changed and go to the page when this fires. */
  activityTimer: ReturnType<typeof setTimeout> | null;
  /** Auto's count for the asks of the runs and the wake turn. */
  bg: ApprovalCount;
  /** Work: the user picked "allow all edits" in this process: the agent no longer asks for edits. */
  editsGranted: boolean;
  /** Work: the user picked an "always" option: the agent may run calls with no request. */
  granted: boolean;
  /** The agent compacts the conversation now. */
  compaction: CompactionState | null;
  /**
   * The batch of hooks the agent waits on now: its `hook_execution` names the same event, tool and prompt id.
   * `agentMs`: the agent's stamp of its start; a text chunk stamped later is the model's next output.
   */
  hookRun: { state: HookRunState; promptId: string | null; agentMs: number | null } | null;
  /** A history op runs: the session is busy (no prompt) and holds the engine. */
  op: OpRecord | null;
  /** The agent's command list for this load, from its push or the pull after the load; null until one came. */
  commands: AgentCommand[] | null;
  /** Work: the pull after the load; settles (never rejects) when it answered or missed. */
  commandsPull: Promise<void> | null;
  /** A recap the user asked for is being written; null while none is. */
  recap: RecapWait | null;
  /** Work: the user's Deletes of schedules in flight, by schedule id. */
  deleting: Map<string, DeleteRecord>;
  /** Work: the goal's status as the agent's last `goal_updated` line of this process said; null with none. */
  goal: string | null;
  /**
   * The `reasoning_effort` option ids the agent offers the session and the one it holds, as its last session reply,
   * `config_option_update` or set reply said; null when not known (none yet, or a model change since).
   */
  efforts: string[] | null;
  effort: string | null;
  /** Last known opt-in `/perf-metrics` state for this session (fallback when `opts.perfMetricsOf` is not set). */
  perfMetrics: boolean;
  /** What the model was told of its model ({@link PromptModels}); null: read from the disk before the next prompt. */
  models: PromptModels | null;
  /**
   * The model a sent note named. The agent stores a prompt only once it goes to the model (a blocked prompt or a
   * built-in stores none), so the disk says before the next prompt whether the model read it.
   */
  noted: string | null;
}

/** The wait for one recap: its start, the watchdog, and the end its `done` resolves with. */
interface RecapWait {
  startedAt: number;
  timer: ReturnType<typeof setTimeout> | null;
  settle: (end: RecapEnd) => void;
}

/**
 * Work: the calls of one folder that run now, by session and call id, and whether each may change the folder; `gen`
 * goes up when such a call is allowed and when it ends. Facts read before a change are stale after it.
 */
interface FolderCalls {
  gen: number;
  busy: Map<string, FolderCall>;
}

/**
 * `changes`: it may change files, links or names. `wide`: it may do so in any folder (a call the user or Bypass
 * allowed, or one the agent runs on an "always" grant); a call Auto allowed stays in its folder, so it reaches only
 * folders that hold it or that it holds. `stays`: a Bypass call that can go on after it reports its end; it leaves
 * only when the process exits.
 */
interface FolderCall {
  changes: boolean;
  wide: boolean;
  stays?: true;
  /** The keys of the temp root records the call also sits in. */
  reach?: string[];
}

/** The `gen` of the Work folder and of each temp root at a request's entry. */
interface Seen {
  work: number;
  temps: Map<string, number>;
}

interface Running {
  process: AgentProcess;
  fingerprint: EndpointFingerprint;
  agentVersion: string;
  models: NonNullable<InitializeFacts['models']>;
  embeddedContext: boolean;
  launch: AgentLaunch;
  /** Work: the hook name of this start's guard; a shell request must name exactly this one. */
  guardHook: string | null;
  /** Work: the hook name of this start's guard for `mlx_browser` calls. */
  browserGuardHook: string | null;
  /** Work: this process answered `_x.ai/subagent/message` as not found (an agent without the feature on). */
  messagesOff: boolean;
  /**
   * The endpoint file's facts per model id at this start, for the About block and to tell a model the engine began to
   * serve later ({@link AgentHost.servedSince}): never the token or the url.
   */
  catalog: ReadonlyMap<string, ModelFacts>;
  /** Work: subprocess memory watchdog attached to this process; null for Chat or when disabled/no pid. */
  memoryGuard: AgentMemoryGuard | null;
}

export interface CreateInput {
  modelId: string;
  /** Personal: what `web_fetch` may open from the start. */
  addresses?: readonly string[];
  /** Personal: a hidden background run; without it the session is one of the thread. */
  run?: RunStart;
  /** Work: the checked folder. Chat always uses its fixed workspace. */
  cwd?: string;
  /** A paired peer started this: a web search key linked from 1Password is used only when already in memory. */
  unlinkedOnly?: boolean;
  /** External remote-control session: attaches NO private account tools (`mlx_gmail`, `mlx_imessage`, `mlx_browser`, `mlx_logins`). */
  isolatedExternal?: boolean;
}

export interface LoadInput {
  modelId: string;
  /** Work: the folder from the session's summary, checked by the caller. */
  cwd?: string;
  /** The conversation's disk entries seed its address ledger in either mode. */
  entries?: readonly TranscriptEntry[];
  /** The conversation's thinking level, set in the agent before a prompt; absent: the model's default. */
  thinking?: ThinkingLevel;
  /**
   * A paired peer started this: a web search key linked from 1Password is used only when already in memory, and a turn
   * it starts, or a load of the session it waits for, leaves the session {@link HostSession.peerLed}.
   */
  unlinkedOnly?: boolean;
  /** External remote-control session: attaches NO private account tools on cold reload. */
  isolatedExternal?: boolean;
}

/** `mlx_personal` of a session, its system prompt, and the run it is for. */
interface PersonalParts {
  server: PersonalServerInput;
  system: string;
  run: RunStart | null;
}

export interface CreatedSession {
  sessionId: string;
  modelId: string;
  cwd: string;
  agentName: string;
  toolCount: number | null;
  /** The session has `mlx_web`. */
  web: boolean;
  /** Personal: the accounts of the user whose server the session has. */
  accounts: SessionAccounts;
}

type ExitWaiter = (exit: AgentExit) => void;

export class AgentHost {
  readonly mode: ChatMode;
  private readonly opts: AgentHostOptions;
  private readonly timings: HostTimings;
  private readonly now: () => number;
  private state: AgentModeState['state'] = 'stopped';
  private stale = false;
  /** See {@link markStaleSoon}. */
  private staleSoon = false;
  /** `session/new` calls in flight: a `session_start` hook line of a session not known yet belongs to one of them. */
  private sessionsNew = 0;
  private readonly creates = new Set<CreateRecord>();
  /** Sessions not known yet whose `session_start` batch was handed on: the batch's notes follow it. */
  private readonly startedEarly = new Set<string>();
  /**
   * The engine restarted under the running process: it can never reach the engine again. Its commands and monitors
   * run on until the user's next message, which restarts it.
   */
  private engineLost = false;
  private failure: ChatFailure | null = null;
  /** Work: the PDF tool's files were written at the last start (false: a file of the person's holds a name); null before one. */
  private pdfToolOpen: boolean | null = null;
  private machine: MachineFacts | null = null;
  /** Work: the app's `read-pdf`, as the last agent start found it in the agent home; null when that file is not the app's. */
  private appWorkflow: AppWorkflow | null = null;
  private running: Running | null = null;
  /** An in-flight endpoint check, and at most one trailing follow-up check queued behind it. */
  private endpointCheck: Promise<void> | null = null;
  private endpointCheckQueued: Promise<void> | null = null;
  /** A process being stopped: it holds no new work, and the next start waits for its exit. */
  private retiring: Running | null = null;
  private starting: Promise<Running> | null = null;
  /** The process of the launch in flight, before its self-check passed. */
  private launchingProcess: AgentProcess | null = null;
  /** Raised by close and restart: a launch that started before is stopped when it finishes. */
  private generation = 0;
  private closed = false;
  private readonly sessions = new Map<string, HostSession>();
  /** Every `server_status ready` seen, keyed by session id, from before the session reply on. */
  private readonly readyServers = new Map<string, Set<string>>();
  /** Each waiter answers whether it is done; one not done yet stays for the next server. */
  private readonly readyWaiters = new Map<string, Array<() => boolean>>();
  private readonly exitWaiters = new Set<ExitWaiter>();
  /**
   * Work: by folder (its path with each part folded), the calls that run there. Every session and turn on the folder
   * shares it, and neither a turn's end nor Stop clears it: a call leaves only when it reports an end or the process
   * exits.
   */
  private readonly folders = new Map<string, FolderCalls>();
  /** Work: child session id → its parent, from the parent's `subagent_spawned`; until the process exits. */
  private readonly children = new Map<string, HostSession>();
  /** Work: each running agent's own live lines, and the Agent views that watch one. */
  private readonly watches: AgentWatches | null;
  /**
   * Work permission requests from their arrival to their answer, by asking session and tool call id. `gone`: the agent
   * stopped waiting before the card opened (Auto's checks, an edit's landing), so the card must not open.
   */
  private readonly deciding = new Map<string, { gone: boolean }>();
  /** Work: question calls of each typed turn or wake turn so far. */
  private readonly questionCalls = new WeakMap<TurnRecord | WakeRecord, number>();
  /** Sign-in cards each typed turn, wake turn or run opened so far. */
  private readonly loginCalls = new WeakMap<object, number>();
  /** Work: the agent's own request behind each open question card; its texts are the reply's keys. */
  private readonly questionRequests = new WeakMap<Interaction, QuestionRequest>();
  /** Chat: the call each open web card is about. */
  private readonly webAsks = new WeakMap<Interaction, WebAsk>();
  /** The call each open browser card is about. */
  private readonly browserAsks = new WeakMap<Interaction, BrowserAsk>();
  /** Work: the owner id of each open ordinary card of the session's own browser request (a user hook asked too). */
  private readonly ownBrowserCards = new WeakMap<Interaction, string>();
  /** Work: the `mlx_web` call behind an open helper permission card (null when its input is not a valid object). */
  private readonly helperWebCalls = new WeakMap<
    PermissionInteraction,
    { tool: WebGateTool; input: Record<string, unknown> } | null
  >();
  /**
   * Work: the agent tab each ordinary card of a browser click, type or press on a known site acts on (a helper's, or
   * one a user hook asked for), as its request came.
   */
  private readonly browserActCards = new WeakMap<Interaction, number | null>();
  /** Work: the open helper permission cards of a browser `open` or `type`; after a mail read only the user answers them. */
  private readonly helperBrowserMailCards = new WeakSet<PermissionInteraction>();
  /** Work: open permission cards of `mlx_gmail` search/read calls that fell back from `workGmailAnswer`. */
  private readonly gmailReadCards = new WeakSet<Interaction>();
  /** Work: open permission cards of `mlx_imessage` read calls that fell back from `workIMessageAnswer`. */
  private readonly imessageReadCards = new WeakSet<Interaction>();
  /** Work: the words a never-allow answer to an open command card would keep, as the command holds them. */
  private readonly neverOffers = new WeakMap<Interaction, NeverOffer>();
  /** Work: never-allow rule hits of each typed turn, wake turn or run so far. */
  private readonly neverHits = new WeakMap<object, number>();
  /**
   * Work: each open MCP card's server name and form (the option values the server reads stay here), or, for a link,
   * its `elicitationId`.
   */
  private readonly mcpForms = new WeakMap<
    Interaction,
    { server: string; specs: FieldSpec[] | null; elicitationId: string | null }
  >();
  /**
   * Work: by session, the link requests whose page the user opened in this process's life, oldest first, each by its
   * server's own name and `elicitationId` (two servers may use the same id). Only these get a "finished in the
   * browser" line, once each.
   */
  private readonly mcpOpened = new Map<string, Array<{ server: string; elicitationId: string }>>();
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private crashes: number[] = [];
  private mismatches = 0;
  /** Monotonic counter for opt-in perf-metrics sync operations; bumped per target session on explicit toggles. */
  private perfMetricsSeq = 0;
  /** {@link clear} calls so far: a session asked for before one is not made after it. */
  private clears = 0;
  /** {@link clear} runs: no process starts. */
  private clearing = false;
  /** Latest explicit perf-metrics toggle generation per session id. */
  private readonly perfMetricsGen = new Map<string, number>();
  /** Per-session serialization tail for `/v1/debug/perf-metrics` requests. */
  private readonly perfMetricsChains = new Map<string, Promise<void>>();
  /** Session ids whose latest explicit Off toggle has not yet been acknowledged by the engine. */
  private readonly pendingPerfMetricsOff = new Set<string>();

  constructor(options: AgentHostOptions) {
    this.mode = options.mode;
    this.opts = options;
    this.timings = { ...DEFAULT_TIMINGS, ...options.timings };
    this.now = options.now ?? Date.now;
    this.watches =
      options.mode === 'work'
        ? new AgentWatches({
            read: (childId) => readAgentUpdates(this.opts.sessionDir?.(childId) ?? null),
            needles: () => this.opts.needles?.() ?? [],
            send: (sessionId, event) => this.opts.listener?.onAgentEntries?.(sessionId, event),
            now: () => this.now(),
          })
        : null;
  }

  private get personal(): PersonalAgentSource | undefined {
    return this.opts.personal?.();
  }

  /** A background run of Personal is not in it: it is the app's own work. */
  modeState(): AgentModeState {
    let turnsInFlight = 0;
    let background = 0;
    let tasks = 0;
    for (const s of this.sessions.values()) {
      if (s.run !== null) continue;
      if (s.turn !== null) turnsInFlight++;
      if (hasBackground(s)) background++;
      tasks += s.tracker.taskCount();
    }
    return {
      state: this.state,
      stale: this.stale,
      failure: this.failure,
      agentVersion: this.running?.agentVersion ?? null,
      turnsInFlight,
      background,
      tasks,
      engineLost: this.engineLost,
    };
  }

  /** Work: the PDF tool is there, as the last agent start wrote its files; null before the first start. */
  pdfTool(): boolean | null {
    return this.pdfToolOpen;
  }

  /** The models of the running process, or null when it is not running. `thinking`: the levels it lists for the model. */
  models(): Array<{ modelId: string; contextTokens: number | null; thinking: ModelThinking | null }> | null {
    const running = this.running;
    if (running === null) return null;
    return running.models.map((m) => ({
      modelId: m.modelId,
      contextTokens: m.contextTokens,
      thinking: modelThinking(m.efforts),
    }));
  }

  launchInfo(): AgentLaunch | null {
    return this.running?.launch ?? null;
  }

  isHot(sessionId: string): boolean {
    return this.sessions.get(sessionId)?.hot === true;
  }

  /** As {@link isHot}, but false from the moment the process begins to stop. */
  isLoaded(sessionId: string): boolean {
    return this.running !== null && this.isHot(sessionId);
  }

  /** Work: child session ids of currently running subagents/workflow agents spawned under `sessionId`. */
  activeChildSessionIds(sessionId: string): string[] {
    const session = this.sessions.get(sessionId);
    if (session === undefined) return [];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const agent of session.tracker.live().agents) {
      if (agent.childId !== sessionId && !seen.has(agent.childId)) {
        seen.add(agent.childId);
        out.push(agent.childId);
      }
    }
    return out;
  }

  /** Updates the in-memory fallback perf-metrics flag on a loaded session and invalidates older best-effort resyncs. */
  setSessionPerfMetrics(sessionId: string, enabled: boolean): void {
    this.perfMetricsSeq += 1;
    this.perfMetricsGen.set(sessionId, this.perfMetricsSeq);
    if (enabled) this.pendingPerfMetricsOff.delete(sessionId);
    else this.markPerfMetricsPendingOff(sessionId);
    const session = this.sessions.get(sessionId);
    if (session !== undefined) session.perfMetrics = enabled;
  }

  /**
   * Best-effort sync of opt-in perf metrics to the local inference engine for explicit toggles.
   * Serialized per session id with a monotonic generation counter so newer toggles always supersede or run after
   * earlier ones. Never throws; skips quietly when no local endpoint is configured or reachable.
   */
  syncPerfMetrics(
    sessionIds: readonly string[],
    enabled: boolean,
    signal?: AbortSignal,
  ): Promise<PerfMetricsAnswer | 'no-endpoint'> {
    const uniqueIds: string[] = [];
    const seen = new Set<string>();
    for (const id of sessionIds) {
      if (!seen.has(id)) {
        seen.add(id);
        uniqueIds.push(id);
      }
    }
    if (uniqueIds.length === 0) return Promise.resolve('ok');
    this.perfMetricsSeq += 1;
    const gen = this.perfMetricsSeq;
    const prevSet = new Set<Promise<void>>();
    for (const id of uniqueIds) {
      this.perfMetricsGen.set(id, gen);
      if (enabled) this.pendingPerfMetricsOff.delete(id);
      else this.markPerfMetricsPendingOff(id);
      const prev = this.perfMetricsChains.get(id);
      if (prev !== undefined) prevSet.add(prev);
    }
    const prevs = [...prevSet];
    const op = (async (): Promise<PerfMetricsAnswer | 'no-endpoint'> => {
      if (prevs.length > 0) await Promise.all(prevs);
      const activeIds = uniqueIds.filter((id) => this.perfMetricsGen.get(id) === gen);
      if (activeIds.length === 0) return 'ok';
      if (signal?.aborted) return 'aborted';
      let endpoint: SelectTarget | null;
      try {
        endpoint = await this.opts.readEndpoint();
      } catch {
        return 'no-endpoint';
      }
      if (endpoint === null) return 'no-endpoint';
      const stillActive = activeIds.filter((id) => this.perfMetricsGen.get(id) === gen);
      if (stillActive.length === 0) return 'ok';
      if (signal?.aborted) return 'aborted';
      let last: PerfMetricsAnswer = 'ok';
      for (let i = 0; i < stillActive.length; i += PERF_METRICS_BATCH_MAX) {
        const batch = stillActive
          .slice(i, i + PERF_METRICS_BATCH_MAX)
          .filter((id) => this.perfMetricsGen.get(id) === gen);
        if (batch.length === 0) continue;
        last = await setPerfMetrics(endpoint, batch, enabled, {
          maxMs: this.timings.perfMetricsMs,
          ...(signal === undefined ? {} : { signal }),
        });
        if (!enabled && last === 'ok') {
          for (const id of batch) {
            if (this.perfMetricsGen.get(id) === gen) this.pendingPerfMetricsOff.delete(id);
          }
        } else if (!enabled && last === 'unsupported') {
          for (const id of stillActive) {
            if (this.perfMetricsGen.get(id) === gen) this.pendingPerfMetricsOff.delete(id);
          }
        }
        if (last !== 'ok') break;
      }
      return last;
    })();
    const tail = op.then(
      () => {},
      () => {},
    );
    for (const id of uniqueIds) this.perfMetricsChains.set(id, tail);
    void tail.finally(() => {
      for (const id of uniqueIds) {
        if (this.perfMetricsChains.get(id) === tail) this.perfMetricsChains.delete(id);
      }
    });
    return op;
  }

  /**
   * Best-effort turn-start or subagent-spawn resync (`enabled: true`), or retry of an unacknowledged explicit Off
   * (`enabled: false`) when `pendingPerfMetricsOff` still holds `targetId`.
   * Reads live perf-metrics state and captures the current generation before queuing on `targetId`'s chain,
   * then re-checks both inside the chain and after reading the endpoint so a concurrent toggle can never be
   * overwritten by a stale resync.
   */
  private resyncPerfMetrics(
    session: HostSession,
    targetId: string,
    signal?: AbortSignal,
  ): Promise<PerfMetricsAnswer | 'no-endpoint'> {
    const enabled = this.isPerfMetricsEnabled(session);
    if (!enabled && !this.pendingPerfMetricsOff.has(targetId)) return Promise.resolve('ok');
    const ownerGen = this.perfMetricsGen.get(session.id) ?? 0;
    const targetGen = this.perfMetricsGen.get(targetId) ?? 0;
    const stillValid = (): boolean =>
      this.isPerfMetricsEnabled(session) === enabled &&
      (this.perfMetricsGen.get(session.id) ?? 0) === ownerGen &&
      (this.perfMetricsGen.get(targetId) ?? 0) === targetGen &&
      (enabled || this.pendingPerfMetricsOff.has(targetId));
    const prev = this.perfMetricsChains.get(targetId);
    const op = (async (): Promise<PerfMetricsAnswer | 'no-endpoint'> => {
      if (prev !== undefined) await prev;
      if (!stillValid()) return 'ok';
      if (signal?.aborted) return 'aborted';
      let endpoint: SelectTarget | null;
      try {
        endpoint = await this.opts.readEndpoint();
      } catch {
        return 'no-endpoint';
      }
      if (endpoint === null) return 'no-endpoint';
      if (!stillValid()) return 'ok';
      if (signal?.aborted) return 'aborted';
      const answer = await setPerfMetrics(endpoint, [targetId], enabled, {
        maxMs: this.timings.perfMetricsMs,
        ...(signal === undefined ? {} : { signal }),
      });
      if (!enabled && (answer === 'ok' || answer === 'unsupported') && stillValid()) {
        this.pendingPerfMetricsOff.delete(targetId);
      }
      return answer;
    })();
    const tail = op.then(
      () => {},
      () => {},
    );
    this.perfMetricsChains.set(targetId, tail);
    void tail.finally(() => {
      if (this.perfMetricsChains.get(targetId) === tail) this.perfMetricsChains.delete(targetId);
    });
    return op;
  }

  private isPerfMetricsEnabled(session: HostSession): boolean {
    return this.opts.perfMetricsOf?.(session.id) ?? session.perfMetrics;
  }

  private markPerfMetricsPendingOff(sessionId: string): void {
    this.pendingPerfMetricsOff.delete(sessionId);
    this.pendingPerfMetricsOff.add(sessionId);
    while (this.pendingPerfMetricsOff.size > PERF_METRICS_PENDING_OFF_MAX) {
      const oldest = this.pendingPerfMetricsOff.values().next().value;
      if (oldest === undefined) break;
      this.pendingPerfMetricsOff.delete(oldest);
    }
  }

  private forgetPerfMetrics(sessionId: string): void {
    const session = this.sessions.get(sessionId);
    if (session !== undefined) {
      for (const [child, parent] of this.children) {
        if (parent === session) this.pendingPerfMetricsOff.delete(child);
      }
    }
    this.pendingPerfMetricsOff.delete(sessionId);
  }

  /** Resolves once a process being stopped has exited, so `isHot` answers for the process that will take the call. */
  async settled(): Promise<void> {
    if (this.retiring !== null) await this.retiring.process.exited;
  }

  /** A typed turn, a wake turn or a history op runs: no prompt, rename or reseed. A workflow run alone is not busy. */
  isBusy(sessionId: string): boolean {
    const s = this.sessions.get(sessionId);
    return s !== undefined && (s.turn !== null || s.wake !== null || s.op !== null);
  }

  /** A typed turn, engine work or a history op: no history op and no model change. */
  engineBusy(sessionId: string): boolean {
    const s = this.sessions.get(sessionId);
    return s !== undefined && (s.turn !== null || hasBackground(s));
  }

  /** {@link engineBusy}, or a command or monitor runs: no delete. */
  isWorking(sessionId: string): boolean {
    const s = this.sessions.get(sessionId);
    return this.engineBusy(sessionId) || (s !== undefined && processWork(s));
  }

  /**
   * Work: the folder of each session that works now: a turn, a wake, a run, a helper, a history op, a command or a
   * monitor runs, its goal runs, or it is being created.
   */
  workingFolders(): string[] {
    const out: string[] = [];
    for (const s of this.sessions.values()) {
      if (this.isWorking(s.id) || this.goalRuns(s.id) || s.creating) out.push(s.cwd);
    }
    return out;
  }

  /** Work: the session's workflow runs of the running process: the live ones, then the newest ended ones. */
  runs(sessionId: string): RunView[] {
    const s = this.sessions.get(sessionId);
    return s === undefined ? [] : runViews(s);
  }

  /** Work: the session's runs a Stop can reach now: the live ones, and the ended ones that wait and the agent stops. */
  stoppableRuns(sessionId: string): Set<string> {
    const s = this.sessions.get(sessionId);
    const out = new Set<string>();
    if (s === undefined) return out;
    for (const runId of s.runs.keys()) out.add(runId);
    for (const [runId, run] of s.endedRuns) if (STOPPABLE_WAITS.has(run.status)) out.add(runId);
    return out;
  }

  /** A run, a command, a monitor or a helper of the session ended with a wake the agent has not started yet. */
  wakeDue(sessionId: string): boolean {
    const s = this.sessions.get(sessionId);
    return s !== undefined && (s.wakeDue !== null || s.runWake !== null);
  }

  /**
   * Work: the session's goal is `active` in the running process: the agent starts its next round by itself, so a
   * queued message waits for the goal to pause.
   */
  goalRuns(sessionId: string): boolean {
    const s = this.sessions.get(sessionId);
    return s !== undefined && s.hot && s.goal === 'active';
  }

  /** The engine restarted under live commands or monitors: only a message the user sends may restart the agent. */
  engineLostTasks(): boolean {
    return this.lostTasks();
  }

  /** Work: the live facts of the session's background work, for a page's `sync`. */
  liveActivity(sessionId: string): LiveActivity {
    const session = this.sessions.get(sessionId);
    return session === undefined
      ? { helpers: [], agents: [], tasks: [], schedules: [], reports: [], stoppedByYou: [] }
      : this.liveOf(session);
  }

  /**
   * Whether the typed turn's prompt is not answered yet: a turn starting, or its `session/prompt` with no reply. Read
   * per stdout line, so a line after the reply in the same chunk already reads false.
   */
  promptOpen(sessionId: string): boolean {
    const turn = this.sessions.get(sessionId)?.turn;
    if (turn == null) return false;
    if (turn.prompt === null) return !turn.between;
    return turn.prompt.client.isPending(turn.prompt.id);
  }

  turnState(sessionId: string): TurnState | null {
    const s = this.sessions.get(sessionId);
    return s === undefined ? null : shownTurn(s);
  }

  openInteractions(sessionId: string): Interaction[] {
    const s = this.sessions.get(sessionId);
    return s === undefined ? [] : [...s.interactions.values()].map((o) => o.interaction);
  }

  /** Work: the helper session whose call an open card is; none for the session's own call or a card that is gone. */
  openChild(sessionId: string, interactionId: string): { child?: string } {
    const s = this.sessions.get(sessionId);
    const open = s?.interactions.get(interactionId);
    return s === undefined || open === undefined ? {} : childOf(s, open.callSession);
  }

  /** Work: "allow all edits" was picked in this session's process. */
  editsGranted(sessionId: string): boolean {
    return this.sessions.get(sessionId)?.editsGranted === true;
  }

  compaction(sessionId: string): CompactionState | null {
    const state = this.sessions.get(sessionId)?.compaction;
    return state == null ? null : { ...state };
  }

  hookRun(sessionId: string): HookRunState | null {
    const run = this.sessions.get(sessionId)?.hookRun;
    return run == null ? null : { ...run.state };
  }

  /** A recap the user asked for is being written in the session; null while none is. */
  recapState(sessionId: string): RecapState | null {
    const wait = this.sessions.get(sessionId)?.recap;
    return wait == null ? null : { startedAt: wait.startedAt };
  }

  sessionModel(sessionId: string): string | null {
    return this.sessions.get(sessionId)?.modelId ?? null;
  }

  /** The address ledger of a session the host knows. */
  ledger(sessionId: string): AddressLedger | null {
    return this.sessions.get(sessionId)?.ledger ?? null;
  }

  /** Personal: the session holds text of somebody else: a page, a search result, a file or a pasted part. */
  hasRead(sessionId: string): boolean {
    return this.sessions.get(sessionId)?.hasRead === true;
  }

  /** Personal: the accounts whose servers the session has; null while the running process does not hold it. */
  sessionAccounts(sessionId: string): AccountsOn | null {
    const session = this.sessions.get(sessionId);
    if (session?.hot !== true) return null;
    return { mail: session.gmailAccounts, messages: session.imessage, github: session.github };
  }

  /**
   * The host's sessions with their flags. `busy`: a typed turn runs; `stopping`: it ends for a recorded cause;
   * `asks`: open requests; `background`: engine work (a workflow run, a wake turn, a helper) or a history op is live;
   * `helpers`: a subagent of the conversation's own runs; `tasks`: its live commands and monitors; `op`: the history op
   * or the recap that runs now; `promptedAt`: when the typed turn started (null with none). Without the background runs
   * of Personal.
   */
  active(): Array<{
    sessionId: string;
    busy: boolean;
    promptedAt: number | null;
    waiting: boolean;
    asks: number;
    stopping: boolean;
    background: boolean;
    helpers: boolean;
    tasks: number;
    op: HistoryOp | 'recap' | null;
  }> {
    return [...this.sessions.values()]
      .filter((s) => s.run === null && (s.hot || s.turn !== null || hasBackground(s) || s.recap !== null))
      .map((s) => ({
        sessionId: s.id,
        busy: s.turn !== null,
        promptedAt: s.turn?.startedAt ?? null,
        waiting: s.interactions.size > 0,
        asks: s.interactions.size,
        stopping: s.turn !== null && s.turn.recorded !== null,
        background: hasBackground(s),
        helpers: s.tracker.ownHelperCount() > 0,
        tasks: s.tracker.taskCount(),
        op: opOf(s),
      }));
  }

  /** The history op or the recap of the session that runs now, or null. */
  opOf(sessionId: string): HistoryOp | 'recap' | null {
    const s = this.sessions.get(sessionId);
    return s === undefined ? null : opOf(s);
  }

  /**
   * A config change (endpoint, providers, models, binary). The host restarts as soon as no turn, create, wake, workflow
   * run, helper, command or monitor is live.
   */
  markStale(): void {
    if (this.running === null && this.starting === null) return;
    this.stale = true;
    for (const s of this.sessions.values()) s.turn?.gap?.();
    this.emitState();
    this.restartIfIdle();
  }

  /**
   * A config change that can wait. As {@link markStale}, but the process also stays for a run that waits on the person,
   * which only it can resume.
   */
  markStaleSoon(): void {
    if (this.running === null && this.starting === null) return;
    this.staleSoon = true;
    this.restartIfIdle();
  }

  /** A setting changed since the running process started: its next start reads the new one. */
  startsAnew(): boolean {
    return this.stale || this.staleSoon;
  }

  /** Leaves `failed` and `blocked`: stops the process; the next use starts a new one. */
  async restart(): Promise<void> {
    this.crashes = [];
    this.mismatches = 0;
    this.failure = null;
    await this.abandonLaunch();
    await this.stopProcess();
    this.state = 'stopped';
    this.emitState();
  }

  /**
   * Stops the agent, forgets every session with its ledger and its keys, then calls `erase` for the files in the agent's
   * home. No process starts and no session is made until that ended.
   */
  async clear(erase: () => Promise<void>): Promise<void> {
    this.clears += 1;
    this.clearing = true;
    try {
      for (const s of this.sessions.values()) if (s.turn !== null) this.cancelTurn(s, 'cancelled');
      await this.restart();
      for (const id of this.sessions.keys()) this.drop(id);
      await erase();
    } finally {
      this.clearing = false;
    }
  }

  /** A turn, a session being made or a background run of Personal is live. */
  hasTurns(): boolean {
    return this.creates.size > 0 || [...this.sessions.values()].some((s) => s.turn !== null);
  }

  /**
   * Re-reads the endpoint while turns run (on runtime events). A missing file cancels every running turn as
   * `inference-lost`; a missing or changed one stops every workflow run (the process holds the old address and
   * token, so its helpers can never reach the engine again) and marks the engine lost.
   *
   * Overlapping calls collapse into at most one in-flight probe plus one trailing follow-up probe after the in-flight
   * probe settles, so bursts never stack concurrent reads and a stop/change transition during an in-flight probe is
   * never dropped.
   */
  checkEndpoint(): Promise<void> {
    if (this.running === null) return Promise.resolve();
    if (this.endpointCheck !== null) {
      if (this.endpointCheckQueued !== null) return this.endpointCheckQueued;
      const inFlight = this.endpointCheck;
      const queued: Promise<void> = inFlight
        .catch(() => {})
        .then(() => {
          if (this.endpointCheckQueued === queued) this.endpointCheckQueued = null;
          return this.checkEndpoint();
        });
      this.endpointCheckQueued = queued;
      return queued;
    }
    const current: Promise<void> = this.runCheckEndpoint().finally(() => {
      if (this.endpointCheck === current) this.endpointCheck = null;
    });
    this.endpointCheck = current;
    return current;
  }

  private async runCheckEndpoint(): Promise<void> {
    const running = this.running;
    if (running === null) return;
    const endpoint = await this.opts.readEndpoint();
    if (this.running !== running) return;
    if (endpoint === null) {
      for (const s of this.sessions.values()) if (s.turn !== null) this.cancelTurn(s, 'inference-lost');
      this.stopAllRuns();
      this.engineMoved();
      return;
    }
    if (!sameEndpoint(endpointFingerprint(endpoint), running.fingerprint)) {
      this.stopAllRuns();
      this.engineMoved();
    }
  }

  /** The running process holds an engine address or token that is gone: stale, and its commands wait for a message. */
  private engineMoved(): void {
    if (this.running !== null) this.engineLost = true;
    this.markStale();
  }

  /**
   * Work: the user's Stop of one workflow run, through `_x.ai/workflows/stop`: a live run, or one that waits on the
   * person and the agent can stop (it refuses a run out of agents). `not-live` for any other. Its open cards are
   * answered `cancelled` and its browser calls end `stopped` at once; the run leaves on its `cancelled`
   * `workflow_updated` (its browser owner lives on: the agent can resume it), and a rejected or failed stop gives it back.
   */
  async stopRun(sessionId: string, runId: string): Promise<RunStop> {
    return this.stopRunAs(sessionId, runId, 'you');
  }

  private async stopRunAs(sessionId: string, runId: string, by: 'you' | 'engine'): Promise<RunStop> {
    const session = this.sessions.get(sessionId);
    const live = session?.runs.get(runId);
    const ended = session?.endedRuns.get(runId);
    const run = live ?? (ended !== undefined && STOPPABLE_WAITS.has(ended.status) ? ended : undefined);
    const running = this.running;
    if (session === undefined || run === undefined || running === null) return 'not-live';
    if (!run.stopping) run.stopBy = by;
    run.stopping = true;
    this.armStopTimer(session, runId, run);
    this.closeOwned(session, (o) => o.kind === 'run' && o.runId === runId, 'cancelled');
    // The agent may refuse, and can resume a cancelled run: the run's browser stop, steps and grants stay.
    this.opts.browser?.cancelCalls(session.browserKey, runOwnerId(runId));
    this.emitRuns(session);
    let outcome: 'stopped' | 'rejected' | null = null;
    try {
      outcome = readWorkflowStop(
        await this.call(running, '_x.ai/workflows/stop', { sessionId, runId }, ACP_TIMEOUTS['_x.ai/workflows/stop']),
      );
    } catch {
      outcome = null;
    }
    const held =
      live !== undefined
        ? session.runs.get(runId) === run
        : session.endedRuns.get(runId) === run && run.status !== 'cancelled';
    if (outcome === 'stopped' || !held) return 'stopped';
    endStopping(run);
    this.emitRuns(session);
    return outcome ?? 'failed';
  }

  /** `stopping` ends at the drain update; this ends it when that never comes. */
  private armStopTimer(session: HostSession, runId: string, run: RunRecord): void {
    if (run.stopTimer !== null) clearTimeout(run.stopTimer);
    run.stopTimer = setTimeout(() => {
      run.stopTimer = null;
      const held = session.runs.get(runId) === run || session.endedRuns.get(runId) === run;
      if (!run.stopping || !held || this.sessions.get(session.id) !== session) return;
      endStopping(run);
      this.emitRuns(session);
    }, this.timings.stopDrainMs);
    run.stopTimer.unref?.();
  }

  /**
   * Work: a Stop of one command or monitor, through `_x.ai/task/kill` (soft). The task reads `stopping` from the press
   * until its end line, or until the stop fails. `not-live` when the conversation is not loaded in the running process
   * or holds no such live task; a task the agent no longer knows leaves the live facts. `teardown` is the rewind's:
   * the agent counts its result as delivered and starts no wake turn.
   */
  async stopTask(sessionId: string, taskId: string, source: TaskKillSource = 'clientUi'): Promise<TaskStop> {
    const session = this.sessions.get(sessionId);
    const running = this.running;
    if (session === undefined || running === null || !session.hot || !session.tracker.hasTask(taskId))
      return 'not-live';
    if (session.tracker.setStopping(taskId, true)) this.activityNow(session);
    let outcome: ReturnType<typeof readTaskKill> = null;
    try {
      outcome = readTaskKill(
        await running.process.client.requestSoft(
          '_x.ai/task/kill',
          { sessionId, taskId, source },
          this.timings.taskKillMs,
        ),
      );
    } catch {
      outcome = null;
    }
    if (outcome === 'killed' || outcome === 'already_exited') return 'stopped';
    const same = this.running === running && this.sessions.get(sessionId) === session;
    if (outcome === 'not_found') {
      if (same && session.tracker.dropTask(taskId)) {
        this.activityNow(session);
        this.workChanged(session);
      }
      return 'not-live';
    }
    if (same && session.tracker.setStopping(taskId, false)) this.activityNow(session);
    return 'failed';
  }

  /**
   * Work: a Stop of one agent (`childId`, any attempt's id): a subagent of the conversation or an agent of a workflow
   * run, through `_x.ai/subagent/cancel` (soft) with its newest attempt's id. The run's script gets a cancelled result
   * for it and goes on. The agent reads `stopping` from the press until its `subagent_finished`, or until the stop
   * fails; a stop the agent took makes it "Stopped by you". `not-live` when the conversation is not loaded in the
   * running process or holds no such running agent; one the agent says already ended or does not know leaves the live
   * facts (no end line is coming).
   */
  async stopSubagent(sessionId: string, childId: string): Promise<SubagentStop> {
    const session = this.sessions.get(sessionId);
    const running = this.running;
    const helper = session?.tracker.agent(childId) ?? null;
    if (session === undefined || running === null || !session.hot || helper === null) return 'not-live';
    const key = helper.subagentId;
    const active = session.stoppingHelpers.get(key);
    if (active !== undefined) return active;
    let done = false;
    let work!: Promise<SubagentStop>;
    work = (async (): Promise<SubagentStop> => {
      try {
        const alreadyTaken = session.tracker.isHelperStopTaken(helper.childId, helper.subagentId);
        if (session.tracker.setHelperStopping(helper.childId, true, helper.subagentId)) this.activityNow(session);
        if (helper.run === null && !alreadyTaken) {
          this.closeOwned(session, (o) => o.kind === 'helper' && o.childId === helper.childId, 'cancelled');
          this.opts.browser?.cancelCalls(session.browserKey, helperOwnerId(helper.childId), {
            dropGrants: true,
            pause: true,
          });
        }
        let outcome: ReturnType<typeof readSubagentCancel> = null;
        try {
          outcome = readSubagentCancel(
            await running.process.client.requestSoft(
              '_x.ai/subagent/cancel',
              { subagentId: helper.subagentId },
              this.timings.subagentCancelMs,
            ),
          );
        } catch {
          outcome = null;
        }
        if (outcome === 'cancelled') {
          if (
            this.sessions.get(sessionId) === session &&
            session.tracker.stopTaken(helper.childId, helper.subagentId)
          ) {
            this.activityNow(session);
          }
          return 'stopped';
        }
        const same = this.running === running && this.sessions.get(sessionId) === session;
        if (outcome === 'already_finished' || outcome === 'not_found') {
          if (same && session.tracker.dropHelper(helper.childId, helper.subagentId)) {
            this.agentsSettled(session);
            this.activityNow(session);
            this.workChanged(session);
          }
          return 'not-live';
        }
        if (
          same &&
          !session.tracker.isHelperStopTaken(helper.childId, helper.subagentId) &&
          session.tracker.setHelperStopping(helper.childId, false, helper.subagentId)
        ) {
          this.activityNow(session);
          if (helper.run === null) this.opts.browser?.ownerResumes(session.browserKey, helperOwnerId(helper.childId));
        }
        return 'failed';
      } finally {
        done = true;
        if (session.stoppingHelpers.get(key) === work) session.stoppingHelpers.delete(key);
      }
    })();
    if (!done) session.stoppingHelpers.set(key, work);
    return work;
  }

  /**
   * Work: the user's message to one of the conversation's own subagents, steered into its running turn through
   * `_x.ai/subagent/message` (soft, no `queue`). Sent only while the tracker holds the helper as running and not
   * stopping: to one that ended the agent would start a new turn of it whose result reaches no one. `gone` when it does
   * not, and for the agent's `rejected` and `channel_closed`. A process that answers the method as not found takes no
   * message again (`off`). No reply in time is `unsure`: the message may have arrived, and nothing is sent again.
   * `peer`: a paired peer's words, so the session is {@link HostSession.peerLed} from the send, whatever the reply.
   */
  async messageSubagent(sessionId: string, childId: string, text: string, peer = false): Promise<SubagentMessage> {
    const session = this.sessions.get(sessionId);
    const running = this.running;
    const helper = session?.tracker.agent(childId) ?? null;
    if (session === undefined || running === null || !session.hot || helper === null || helper.stopping) return 'gone';
    if (running.messagesOff) return 'off';
    if (helper.address === null) return 'error';
    if (Buffer.byteLength(text, 'utf8') > SUBAGENT_MESSAGE_MAX_BYTES) return 'too-long';
    if (peer) this.peerTakes(session);
    let reply: unknown;
    try {
      reply = await running.process.client.requestSoft(
        '_x.ai/subagent/message',
        { sessionId, agentAddress: helper.address, content: [{ type: 'text', text }] },
        this.timings.subagentMessageMs,
      );
    } catch (error) {
      if (error instanceof AcpSoftTimeoutError) return 'unsure';
      if (error instanceof AcpRpcError && error.code === METHOD_NOT_FOUND) {
        if (this.running === running && !running.messagesOff) {
          running.messagesOff = true;
          for (const s of this.sessions.values()) if (s.tracker.helperCount() > 0) this.activityNow(s);
        }
        return 'off';
      }
      return 'error';
    }
    return messageResult(readSubagentMessage(reply));
  }

  /** Work: `childId` is an agent the session started in the running process (its own child, never a nested one). */
  ownsChild(sessionId: string, childId: string): boolean {
    const parent = this.children.get(childId);
    return parent !== undefined && this.sessions.get(sessionId) === parent;
  }

  /**
   * Work: the Agent view of `window` on one agent of the session (`childId`, the attempt it shows): its file, then its
   * kept live lines past the seam, redacted. While it runs, the window gets its later lines and, at its end, the stored
   * list ({@link AgentHostListener.onAgentEntries}); an agent that ended is one read. `too-many` when the window holds
   * two other live views. The caller checks that the agent is the session's.
   */
  async watchAgent(sessionId: string, childId: string, window: string): Promise<AgentWatchAnswer | 'too-many'> {
    if (this.watches === null) return { childId, attempts: [childId], entries: [], live: false };
    const session = this.sessions.get(sessionId);
    const running = (): boolean =>
      session !== undefined &&
      this.sessions.get(sessionId) === session &&
      this.children.get(childId) === session &&
      session.tracker.agent(childId)?.childId === childId;
    const attempts = session?.tracker.attempts(childId) ?? [childId];
    const start = await this.watches.watch(sessionId, childId, window, running);
    if (start === 'too-many') return start;
    return { childId, attempts, entries: start.entries, live: start.live };
  }

  /** Work: the window's view of the agent closed; nothing more is sent for it. */
  unwatchAgent(childId: string, window: string): void {
    this.watches?.unwatch(childId, window);
  }

  /** Work: no page shows the conversation now, so none of its Agent views gets more lines. */
  unwatchAgents(sessionId: string): void {
    this.watches?.unwatchSession(sessionId);
  }

  /**
   * Work: the user's Delete of one schedule, through `_x.ai/scheduler/delete` (soft), the conversation loaded first
   * when the running agent does not hold it (a paused schedule; the agent fires an overdue one as the session loads).
   * The schedule reads `opening` from the press while it loads, then `removing` until the reply. `deleted` and `gone`
   * take it out of the live facts (the stored `scheduled_task_deleted` ends its row). Throws `engine-lost` while the
   * engine restarted under commands or monitors (a load would restart the agent and stop them),
   * `conversation-busy` while a Delete of it is out, the start, load and guard failures of a turn, and `load-slow` for
   * a cold load past its soft deadline.
   */
  async deleteSchedule(sessionId: string, scheduleId: string, load: LoadInput): Promise<ScheduleDelete> {
    if (this.closed) throw new AgentHostError('agent-crashed');
    if (this.mode !== 'work') return 'gone';
    if (this.lostTasks()) throw new AgentHostError('engine-lost');
    const existing = this.sessions.get(sessionId);
    if (existing?.creating === true || existing?.deleting.has(scheduleId) === true) {
      throw new AgentHostError('conversation-busy');
    }
    const session = existing ?? this.register(sessionId, load.cwd ?? '', load.modelId, false);
    const loaded = session.guarded && session.hot && this.running !== null && !this.stale;
    const record: DeleteRecord = { phase: loaded ? 'removing' : 'opening' };
    session.deleting.set(scheduleId, record);
    this.clearIdle();
    this.syncMemoryGuardActive();
    this.activityNow(session);
    try {
      await this.prepared(load);
      const ready = await this.ensureLoaded(session, load, record, () => false);
      if (ready === null) return 'failed';
      if ('refused' in ready) throw new AgentHostError(ready.refused);
      if (record.phase !== 'removing') {
        record.phase = 'removing';
        this.activityNow(session);
      }
      const end = await this.requestScheduleDelete(ready.running, sessionId, scheduleId);
      if (end !== 'failed' && this.running === ready.running && session.tracker.dropSchedule(scheduleId)) {
        this.workChanged(session);
      }
      return end;
    } finally {
      if (session.deleting.get(scheduleId) === record) session.deleting.delete(scheduleId);
      this.activityNow(session);
      this.idleStep();
    }
  }

  /**
   * Work: Send now. The text goes to the running answer through `_x.ai/interject` (soft), and the agent reads it at
   * its next step. Only while a prompt of the session is open ({@link steerable}): sent with none, the agent would run
   * it as a turn the host did not start. A Stop before the model read it drops it in the agent. Accepted steers add
   * their URLs to the session address ledger unless the turn/wake was cancelled or the ledger was rebuilt since.
   * `peer`: the text is a paired peer's, so the session is {@link HostSession.peerLed} from the send, whatever the reply.
   */
  async steer(sessionId: string, text: string, peer = false): Promise<SteerOutcome> {
    const session = this.sessions.get(sessionId);
    const running = this.running;
    if (this.mode !== 'work' || session === undefined || running === null || !steerable(session, running)) {
      return 'not-now';
    }
    if (peer) this.peerTakes(session);
    const turn = session.turn;
    const wake = session.wake;
    const epoch = session.ledgerEpoch;
    const recordSteered = (accepted: boolean): boolean => {
      if (!accepted) return false;
      const live =
        this.sessions.get(sessionId) === session &&
        this.running === running &&
        session.ledgerEpoch === epoch &&
        !(turn !== null && (turn.cancelled === true || turn.phase === 'cancelling' || turn.recorded === 'cancelled')) &&
        !(wake !== null && (wake.cancelled === true || wake.phase === 'cancelling')) &&
        !(
          turn === null &&
          wake === null &&
          session.wake !== null &&
          (session.wake.cancelled === true || session.wake.phase === 'cancelling')
        );
      if (live) {
        const before = session.ledger.size;
        session.ledger.addUserText(text);
        if (session.ledger.size !== before || session.ledgerDirty) this.saveLedger(session);
      }
      return true;
    };
    let reply: unknown;
    try {
      reply = await running.process.client.requestSoft(
        '_x.ai/interject',
        { sessionId, text, interjectionId: randomUUID() },
        this.timings.steerMs,
      );
    } catch (error) {
      if (error instanceof AcpSoftTimeoutError) {
        return {
          late: error.late.then(
            (lateReply) => recordSteered(readInterject(lateReply)),
            () => false,
          ),
        };
      }
      return 'not-now';
    }
    return recordSteered(readInterject(reply)) ? 'sent' : 'not-now';
  }

  private stopAllRuns(): void {
    for (const s of this.sessions.values())
      for (const runId of s.runs.keys()) void this.stopRunAs(s.id, runId, 'engine');
  }

  /**
   * The provider keys are known (a linked key in use waited for, bounded, unless a paired peer started `input`) and,
   * while Gmail is on for this mode, its endpoint is up and its token fresh; the browser endpoint is up; the sign-in
   * endpoint is up and its switch read. `stopped` aborts once the work it prepares for ended: no linked key is read
   * from then.
   */
  private async prepared(input: LoadInput | CreateInput, stopped?: AbortSignal): Promise<void> {
    await this.opts.providers.settled();
    await this.opts.providers.resolveLinked({
      ...(input.unlinkedOnly === true ? { unlinkedOnly: true } : {}),
      ...(stopped === undefined ? {} : { signal: stopped }),
    });
    await Promise.all([
      this.opts.gmail?.fresh(),
      this.opts.imessage?.serves(this.mode) ? this.opts.imessage.fresh() : undefined,
      this.mode === 'personal' ? this.opts.github?.fresh() : undefined,
      this.opts.browser?.fresh(),
    ]);
    await this.opts.logins?.fresh();
    if (this.mode === 'personal') await this.personal?.fresh();
  }

  /** Starts the process if needed. Resolves when the self-check passed. */
  async start(): Promise<void> {
    await this.ensureRunning();
  }

  async createSession(input: CreateInput): Promise<CreatedSession> {
    const { clears } = this;
    await this.prepared(input);
    if (this.clears !== clears) throw new AgentHostError('agent-crashed');
    const create: CreateRecord = { create: true, run: input.run !== undefined };
    this.creates.add(create);
    this.syncMemoryGuardActive();
    const make = async (): Promise<CreatedSession> =>
      this.createOn(input, await this.ensureRunning(create, true, input.modelId), create);
    try {
      return await make().catch((error: unknown) => {
        const isLost = create.run || create.hadAccounts !== true || !isServerFault(error) || this.clears !== clears;
        if (isLost || !this.leaveAccountsOut()) throw error;
        return make();
      });
    } finally {
      this.creates.delete(create);
      this.idleStep();
    }
  }

  private async createOn(input: CreateInput, running: Running, create: CreateRecord): Promise<CreatedSession> {
    this.clearIdle();
    if (!listsModel(running, input.modelId)) throw new AgentHostError('model-unavailable');
    const cwd = await this.sessionCwd(input.cwd);
    const run = input.run ?? null;
    const isolatedExternal = input.isolatedExternal === true;
    const web = this.sessionWeb(run);
    const images = await this.modelImages(input.modelId);
    const gmail = isolatedExternal ? null : this.sessionGmail(run);
    const imessage = isolatedExternal ? null : this.sessionIMessage(run);
    const github = this.sessionGithub(run);
    const browser = isolatedExternal ? null : this.sessionBrowser(images);
    const logins = isolatedExternal ? null : this.sessionLogins();
    const accounts: SessionAccounts = { mail: gmail !== null, messages: imessage !== null, github: github !== null };
    create.hadAccounts = this.mode === 'personal' && Object.values(accounts).includes(true);
    let personal: PersonalParts | null = null;
    const ledgerFile = this.newLedgerFile();
    const gateFile = this.gateFileFor(ledgerFile);
    const ledger = new AddressLedger();
    for (const address of input.addresses ?? []) ledger.addPageUrl(address);
    let reply: ReturnType<typeof readSessionReply>;
    saveLedgerFile(ledgerFile, ledger.members());
    if (gateFile !== null) saveGateFile(gateFile, { mode: 'open' });
    this.sessionsNew += 1;
    try {
      personal = this.sessionPersonal(run, web, accounts);
      const params = this.newParams(
        running,
        cwd,
        input.modelId,
        web,
        ledgerFile,
        gateFile,
        gmail,
        imessage,
        github,
        browser,
        logins,
        images,
        personal,
      );
      reply = readSessionReply(await this.call(running, 'session/new', params, ACP_TIMEOUTS['session/new']));
      if (reply.sessionId === null) throw new AgentHostError('agent-protocol-error');
    } catch (error) {
      removeLedgerFile(ledgerFile);
      removeLedgerFile(gateFile);
      this.opts.gmail?.revokeKey(gmail?.key ?? null);
      this.opts.imessage?.revokeKey(imessage?.key ?? null);
      this.opts.github?.revokeKey(github?.key ?? null);
      this.opts.browser?.revokeKey(browser?.key ?? null);
      this.opts.logins?.revokeKey(logins?.key ?? null);
      this.personal?.revokeKey(personal?.server.key ?? null);
      throw error;
    } finally {
      this.sessionsNew -= 1;
      if (this.sessionsNew === 0) this.startedEarly.clear();
    }
    const session = this.register(reply.sessionId, cwd, input.modelId, false, ledgerFile, gateFile);
    session.models = { start: input.modelId, heard: input.modelId };
    session.run = run;
    session.ledger = ledger;
    this.setPersonalKey(session, personal?.server.key ?? null);
    session.web = web;
    session.isolatedExternal = isolatedExternal;
    session.gmail = gmail !== null;
    session.gmailAccounts = gmail?.accounts ?? [];
    session.gmailKey = gmail?.key ?? null;
    session.imessage = imessage !== null;
    session.imessageKey = imessage?.key ?? null;
    session.github = github !== null;
    session.githubKey = github?.key ?? null;
    session.browser = browser !== null;
    session.browserImages = browser !== null && images;
    session.browserImagesStale = false;
    session.browserKey = browser?.key ?? null;
    session.logins = logins !== null;
    this.setLoginKey(session, logins?.key ?? null);
    session.efforts = reply.efforts;
    session.effort = reply.effort;
    session.creating = true;
    let guard: GuardResult;
    try {
      guard = await this.guard(running, session, reply, input.modelId, true);
    } finally {
      session.creating = false;
    }
    if (!guard.ok) throw new AgentHostError(guard.reason);
    if (this.mode === 'work') {
      this.pullCommands(running, session);
      this.opts.listener?.onSessionReady?.(session.id);
    }
    return {
      sessionId: session.id,
      modelId: input.modelId,
      cwd,
      agentName: guard.agentName,
      toolCount: guard.toolCount,
      web: sessionServers(session, this.mode, this.opts.webServer !== undefined).includes(WEB_SERVER_NAME),
      accounts,
    };
  }

  /** A session of Personal with a server that can be the one that did not start. */
  private hadAccounts(session: HostSession): boolean {
    return this.mode === 'personal' && Object.values(accountsOf(session)).includes(true);
  }

  /** The next session of the thread starts without the servers of the user's accounts. False: it would still get one. */
  private leaveAccountsOut(): boolean {
    this.personal?.sourcesFailed();
    return !Object.values(this.personal?.sources() ?? NO_ACCOUNTS).includes(true);
  }

  /**
   * Starts a turn. Synchronous checks throw (`conversation-busy`); loading a cold session, the guard and the model
   * call run in the background, and `done` resolves when the turn ended. Work: the turn's first prompt names its mode,
   * `plan` when `opts.plan`, else `agent`; an automatic `continue` names none, so the agent keeps the mode it has.
   */
  startTurn(
    sessionId: string,
    text: string,
    load: LoadInput,
    attachments: readonly AttachmentInput[] = [],
    opts: TurnOptions = {},
  ): { turnId: string; done: Promise<TurnResult> } {
    if (this.closed) throw new AgentHostError('agent-crashed');
    const existing = this.sessions.get(sessionId);
    // A run that lost its agent is over: opened again its session would be one of the thread.
    if (opts.outputSchema !== undefined && (existing?.run ?? null) === null) throw new AgentHostError('agent-crashed');
    if (this.isBusy(sessionId) || existing?.creating === true) throw new AgentHostError('conversation-busy');
    if (checkCommand(this.mode, text, existing?.commands ?? null) === 'refused') throw new AgentHostError('slash-text');
    const session = existing ?? this.register(sessionId, load.cwd ?? '', load.modelId, false);
    if (!session.guarded) this.seedLedger(session, load.entries);
    if (load.unlinkedOnly === true) this.peerTakes(session);
    else session.peerLed = false;
    const turn: TurnRecord = {
      turnId: randomUUID(),
      phase: 'starting',
      startedAt: this.now(),
      wait: null,
      select: null,
      recorded: null,
      model: null,
      approvals: 0,
      gmailApprovals: 0,
      imessageApprovals: 0,
      calls: 0,
      refusals: 0,
      approvalEpoch: 0,
      capTimer: null,
      capLeft: null,
      capFrom: 0,
      capHolds: 0,
      graceTimer: null,
      abort: null,
      between: false,
      gap: null,
      toolSeen: false,
      endSeen: false,
      prompt: null,
      lengthStops: 0,
      continues: 0,
      runCommand: this.mode === 'work' ? workflowCommand(text) : null,
    };
    session.turn = turn;
    if (attachments.length > 0 || opts.typed?.hasPasted === true) session.hasRead = true;
    // The agent drops a recap it is writing when a typed prompt comes.
    if (session.recap !== null) this.endRecap(session, session.recap, 'cancelled');
    this.clearIdle();
    this.syncMemoryGuardActive();
    this.emitTurn(session);
    this.emitState();
    const meta: PromptMeta | undefined =
      this.mode === 'work' ? { mode: opts.plan === true ? 'plan' : 'agent' } : undefined;
    const done = this.runTurn(session, turn, text, load, attachments, meta, opts).then((ended) => {
      const result = turn.model === null ? ended : { ...ended, model: turn.model };
      this.finishTurn(session, turn, result);
      return result;
    });
    return { turnId: turn.turnId, done };
  }

  /**
   * The user's stop of the typed turn, else of the wake turn, else of a manual compaction. Open requests of that turn
   * are answered `cancelled` first. A wake and a compaction get `session/cancel` and no grace kill: a kill would also
   * end the workflow runs and the background commands.
   */
  cancel(sessionId: string): boolean {
    const session = this.sessions.get(sessionId);
    if (session === undefined) return false;
    if (session.turn !== null) {
      this.cancelTurn(session, 'cancelled');
      return true;
    }
    const wake = session.wake;
    if (wake === null) return this.stopCompact(session);
    if (wake.phase === 'cancelling') return true;
    wake.cancelled = true;
    wake.phase = 'cancelling';
    this.closeOwned(session, (o) => o.kind === 'wake', 'cancelled');
    this.opts.browser?.ownerEnded(session.browserKey, wake.turnId);
    this.cancelSpawnedHelpers(session, wake.turnId, (entry) => entry.wake === wake);
    this.emitTurn(session);
    const running = this.running;
    if (running !== null) {
      try {
        running.process.client.notify('session/cancel', { sessionId: session.id });
      } catch {
        // The process is gone: the wake ends at its exit.
      }
    }
    return true;
  }

  /** Personal: the time of a background run is over; its turn ends `turn-timeout`. */
  expireRun(sessionId: string): void {
    const session = this.sessions.get(sessionId);
    if (session !== undefined && session.run !== null) this.cancelTurn(session, 'turn-timeout');
  }

  /**
   * Work: the user's answer to a permission request; the option must be one the interaction offered. A deny with a
   * note that is not blank sends the note as `_meta.followup_message`: the agent skips the call, reads the note as the
   * user's message and goes on, so the turn is not marked denied. Returns what the history records of that deny.
   */
  answer(sessionId: string, interactionId: string, optionId: string, note?: string): NoteDeny | null {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined || open.interaction.kind !== 'permission') {
      throw new InteractionError('not-found');
    }
    if (!open.interaction.options.some((o) => o.optionId === optionId)) throw new InteractionError('not-offered');
    if (this.modeOf(sessionId) !== 'ask' && optionId !== REJECT_ONCE_OPTION_ID && optionId !== ALLOW_ONCE_OPTION_ID) {
      throw new InteractionError('not-offered');
    }
    if (note !== undefined && optionId !== REJECT_ONCE_OPTION_ID) throw new InteractionError('not-offered');
    if (optionId !== REJECT_ONCE_OPTION_ID && this.actCardGone(session, open.interaction)) {
      this.replacedBrowser(session, interactionId, open, 'answered');
      return null;
    }
    const withNote = note === undefined ? null : noteAnswer(optionId, note);
    if (withNote !== null) {
      const card = open.interaction;
      if (!card.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once')) {
        throw new InteractionError('not-offered');
      }
      const facts: NoteDeny = {
        toolCallId: card.toolCallId,
        access: card.access,
        card: { ...card, options: [] },
        ...childOf(session, open.callSession),
      };
      this.settleInteraction(session, interactionId, withNote, 'answered');
      return facts;
    }
    if (optionId !== REJECT_ONCE_OPTION_ID) {
      if (this.gmailReadCards.has(open.interaction) && !this.markMailRead(session)) {
        this.settleInteraction(session, interactionId, open.withdrawn, 'answered');
        this.recordDenied(session, open.owner);
        return null;
      }
      if (this.imessageReadCards.has(open.interaction) && !this.markIMessageRead(session)) {
        this.settleInteraction(session, interactionId, open.withdrawn, 'answered');
        this.recordDenied(session, open.owner);
        return null;
      }
      if (this.helperWebCalls.has(open.interaction)) {
        if (session.ledgerDirty) this.saveLedger(session);
        if (session.gateFile !== null) {
          if (this.requiresWebConsent(session)) {
            const call = this.helperWebCalls.get(open.interaction) ?? null;
            const sig = call === null ? null : webGateSignature(call.tool, call.input);
            if (call !== null && sig !== null) {
              const prevGrants = session.gateGrants;
              session.gateGrants = [
                ...prevGrants,
                { id: randomUUID(), tool: call.tool, sig, callId: open.callId, owner: open.owner },
              ].slice(-GATE_GRANTS_MAX);
              if (!this.writeGate(session)) {
                session.gateGrants = prevGrants;
                const deny = open.interaction.options.some(
                  (o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once',
                );
                this.settleInteraction(
                  session,
                  interactionId,
                  deny ? { outcome: { outcome: 'selected', optionId: REJECT_ONCE_OPTION_ID } } : open.withdrawn,
                  'answered',
                );
                this.recordDenied(session, open.owner);
                return null;
              }
            }
          } else if (!existsSync(session.gateFile)) {
            this.writeGate(session);
          }
        }
      }
      const count = this.countOf(session, open.owner);
      if (count !== null) {
        count.approvals = 0;
        count.approvalEpoch += 1;
      }
      if (optionId === ALLOW_EDITS_SESSION_OPTION_ID) session.editsGranted = true;
      if (optionId === ALLOW_EDITS_SESSION_OPTION_ID || optionId === ALWAYS_ALLOW_OPTION_ID) session.granted = true;
      this.callStarted(session, open.callSession, open.interaction.toolCallId, { changes: true, wide: true });
    }
    this.settleInteraction(session, interactionId, { outcome: { outcome: 'selected', optionId } }, 'answered');
    if (optionId === REJECT_ONCE_OPTION_ID) this.recordDenied(session, open.owner);
    return null;
  }

  /**
   * Work: "Never allow" on a command card. The rule (the card's `short` or `exact` words) is kept for the Work folder
   * from now on; this call is denied with the rule's note in this tick, so the agent goes on and the turn is not marked
   * denied. `saved` resolves false when the rule was not kept (the file was not written, or the folder is full); the
   * call is denied all the same. Only a card that offered a rule may take one.
   */
  answerNever(
    sessionId: string,
    interactionId: string,
    scope: 'short' | 'exact',
  ): { denied: RuleDeny; saved: Promise<boolean> } {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    const never = this.opts.never;
    if (session === undefined || open === undefined || never === undefined) throw new InteractionError('not-found');
    const card = open.interaction;
    const offered = this.neverOffers.get(card);
    if (card.kind !== 'permission' || offered === undefined) throw new InteractionError('not-offered');
    const words = scope === 'short' ? offered.short : offered.exact;
    const answer = noteAnswer(REJECT_ONCE_OPTION_ID, neverNote(ruleText(words)));
    if (answer === null) throw new InteractionError('not-offered');
    const { rule, saved } = never.add(session.cwd, words);
    const denied: RuleDeny = {
      toolCallId: card.toolCallId,
      access: card.access,
      card: { ...card, options: [] },
      ...childOf(session, open.callSession),
      ruleId: rule?.id ?? null,
      words: ruleText(words),
      noted: true,
    };
    this.settleInteraction(session, interactionId, answer, 'answered');
    return { denied, saved };
  }

  /**
   * Work, the move to Bypass: whether an open permission card may be answered `allow-once` automatically. False for
   * non-permission cards, cards without `allow-once`, and helper `mlx_web`, browser `open` and browser `type` cards
   * waiting for post-mail consent.
   */
  canAllowOpen(sessionId: string, interactionId: string): boolean {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined || open.interaction.kind !== 'permission') return false;
    if (!open.interaction.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID)) return false;
    const mailBound = this.helperWebCalls.has(open.interaction) || this.helperBrowserMailCards.has(open.interaction);
    if (mailBound && this.requiresWebConsent(session)) return false;
    return true;
  }

  /**
   * Work, the move to Bypass: an open permission card that offers `allow-once` is answered with it, as Bypass answers
   * a new request. The caller wrote its history line first. False when the card is gone, offers no `allow-once`, or is
   * a helper `mlx_web` card waiting for post-mail consent.
   */
  allowOpen(sessionId: string, interactionId: string): boolean {
    if (!this.canAllowOpen(sessionId, interactionId)) return false;
    const session = this.sessions.get(sessionId)!;
    const open = session.interactions.get(interactionId)!;
    if (open.interaction.kind !== 'permission') return false;
    if (this.actCardGone(session, open.interaction)) {
      this.replacedBrowser(session, interactionId, open, 'cancelled');
      return false;
    }
    if (this.gmailReadCards.has(open.interaction) && !this.markMailRead(session)) {
      this.settleInteraction(session, interactionId, open.withdrawn, 'cancelled');
      return false;
    }
    if (this.imessageReadCards.has(open.interaction) && !this.markIMessageRead(session)) {
      this.settleInteraction(session, interactionId, open.withdrawn, 'cancelled');
      return false;
    }
    if (this.helperWebCalls.has(open.interaction)) {
      if (session.ledgerDirty) this.saveLedger(session);
      if (session.gateFile !== null && !existsSync(session.gateFile)) this.writeGate(session);
    }
    this.callStarted(session, open.callSession, open.interaction.toolCallId, {
      changes: true,
      wide: true,
      ...(open.stays ? { stays: true as const } : {}),
    });
    this.settleInteraction(session, interactionId, ALLOW_ONCE_ANSWER, 'answered');
    return true;
  }

  /** Work, the move to Bypass: an open card that offers neither `allow-once` nor `reject-once` is withdrawn. */
  withdrawOpen(sessionId: string, interactionId: string): boolean {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined || open.interaction.kind !== 'permission') return false;
    if (
      open.interaction.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID || o.optionId === REJECT_ONCE_OPTION_ID)
    ) {
      return false;
    }
    this.settleInteraction(session, interactionId, open.withdrawn, 'cancelled');
    this.recordDenied(session, open.owner);
    return true;
  }

  /**
   * Work, the move to Bypass: an open browser card is decided again as a new request of its call in Bypass is
   * ({@link browserAllowAll}). One Bypass allows (a first act on a site) gets its history line, then the checks again
   * (the mode, the owner live and not stopped, the site, post-mail consent, the card still open), then its grant and
   * `allow-once`; a click, type or press whose tab is gone is refused with the tab note. An `open` or `type` card
   * Bypass also asks for stays. False when the card was not allowed.
   */
  async allowOpenBrowser(sessionId: string, interactionId: string): Promise<boolean> {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    const ask = open === undefined ? undefined : this.browserAsks.get(open.interaction);
    const proc = this.running?.process;
    if (session === undefined || open === undefined || ask === undefined || proc === undefined) return false;
    const allowed = (): Extract<BrowserDecision, { kind: 'bypass' }> | null => {
      if (!this.asks(proc, session, open.owner) || session.browserOwners.get(ask.owner)?.stopped === true) return null;
      const now = decideBrowserPermission(ask.call, this.browserFacts(session, ask.owner, this.modeOf(session.id)));
      return now.kind === 'bypass' ? now : null;
    };
    if (allowed() === null) return false;
    const mark = this.browserAllowAllMark(proc, session, open.owner, ask.req);
    const written = await this.writeLine(session, mark);
    const now = session.interactions.get(interactionId) === open ? allowed() : null;
    if (!written || now === null) {
      if (written) this.withdraw(session, mark);
      return false;
    }
    if (isBrowserAct(ask.call) && (ask.tab === null || ask.tab !== this.actTab(session, ask.call))) {
      this.withdraw(session, mark);
      this.replacedBrowser(session, interactionId, open, 'cancelled');
      return false;
    }
    this.grantBrowser(session, ask.owner, ask.toolCallId, ask.call, now.origin, ask.tab, ask.seen);
    this.settleInteraction(session, interactionId, ALLOW_ONCE_ANSWER, 'answered');
    this.opts.listener?.onModeMarked?.(session.id, mark);
    return true;
  }

  /**
   * Work: the user's answer to a plan. A rejection carries the user's feedback to the agent, except for a plan with no
   * text: with no plan file the agent drops the feedback, so none is sent.
   */
  answerPlan(sessionId: string, interactionId: string, decision: 'approved' | 'rejected', feedback?: string): void {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined || open.interaction.kind !== 'plan') {
      throw new InteractionError('not-found');
    }
    const noText = open.interaction.plan.trim() === '';
    this.settleInteraction(session, interactionId, planAnswer(decision, noText ? undefined : feedback), 'answered');
  }

  /**
   * Work: the user's answer to a question card, by option index; the reply names the agent's own texts. An answer
   * that does not fit the card (or a body for another kind of card) is `not-offered`.
   */
  answerQuestion(sessionId: string, interactionId: string, input: QuestionAnswerInput): void {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined) throw new InteractionError('not-found');
    const req = this.questionRequests.get(open.interaction);
    if (open.interaction.kind !== 'question' || req === undefined) throw new InteractionError('not-offered');
    const reply = questionReply(req, input);
    if (reply === null) throw new InteractionError('not-offered');
    this.settleInteraction(session, interactionId, reply, 'answered');
  }

  /**
   * Work: the user's answer to an MCP card. Decline goes as it is. A link's accept (the user opens the page) carries no
   * values, and its id is kept for the server's "done". A form's accept is checked against the form first: values
   * that break its rules come back by field and the card stays open; values that do not fit the card (a count other
   * than the shown fields, a wrong shape, an unusable form) are `not-offered`. No error carries a typed value.
   */
  answerElicit(sessionId: string, interactionId: string, input: McpAnswerInput): Array<McpFieldError | null> | null {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined) throw new InteractionError('not-found');
    const form = this.mcpForms.get(open.interaction);
    if (open.interaction.kind !== 'mcp-input' || form === undefined) throw new InteractionError('not-offered');
    if (input.mcp === 'decline') {
      this.settleInteraction(session, interactionId, MCP_DECLINE, 'answered');
      return null;
    }
    if (open.interaction.unusable !== undefined) throw new InteractionError('not-offered');
    if (form.elicitationId !== null) {
      if ((input.values ?? []).length > 0) throw new InteractionError('not-offered');
      this.linkOpened(session.id, form.elicitationId, form.server);
      this.settleInteraction(session, interactionId, LINK_ACCEPT, 'answered');
      return null;
    }
    if (form.specs === null) throw new InteractionError('not-offered');
    const checked = validateForm(form.specs, input.values ?? []);
    if (checked === null) throw new InteractionError('not-offered');
    if ('errors' in checked) return checked.errors;
    this.settleInteraction(session, interactionId, acceptReply(checked.content), 'answered');
    return null;
  }

  /**
   * The user's answer to a web card (Chat or Work). `allow`: `allow-once` (the `mlx_web` server still checks a fetch
   * address against the ledger); `deny`: `reject-once` with the note that the user did not allow it, so the turn goes
   * on.
   */
  answerWeb(sessionId: string, interactionId: string, choice: 'allow' | 'deny'): void {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined || open.interaction.kind !== 'web') {
      throw new InteractionError('not-found');
    }
    if (choice === 'deny') {
      this.denyWeb(session, interactionId, open, 'answered');
      return;
    }
    if (this.mode === 'work' && session.gateFile !== null && this.requiresWebConsent(session)) {
      const ask = this.webAsks.get(open.interaction);
      const tool: WebGateTool | null = ask === undefined ? null : ask.tool === 'search' ? 'web_search' : 'web_fetch';
      const sig = tool === null || ask === undefined ? null : webGateSignature(tool, ask.input);
      if (tool === null || sig === null) {
        this.denyWeb(session, interactionId, open, 'answered');
        return;
      }
      const prevGrants = session.gateGrants;
      session.gateGrants = [
        ...prevGrants,
        { id: randomUUID(), tool, sig, callId: open.callId, owner: open.owner },
      ].slice(-GATE_GRANTS_MAX);
      if (!this.writeGate(session)) {
        session.gateGrants = prevGrants;
        this.denyWeb(session, interactionId, open, 'answered');
        return;
      }
    }
    if (session.ledgerDirty) this.saveLedger(session);
    this.settleInteraction(session, interactionId, ALLOW_ONCE_ANSWER, 'answered');
  }

  /**
   * An agent's `fill_login` asks the person, in the session whose `mlx_logins` holds `key`: a card owned by the typed
   * turn, else the wake turn, else a live run, that no agent request stands behind. It resolves `fill` or `deny` on
   * {@link answerLogin}; `closed` when it closes with no answer (Stop, the owner's end, the session going, no window,
   * `signal`, {@link LOGIN_ASK_MS}) or no live owner or session has the key; `too_many` past
   * {@link LOGIN_ASKS_PER_TURN_MAX} cards of its owner, with no card.
   */
  async askLogin(key: string, ask: LoginAsk, signal: AbortSignal): Promise<LoginAskAnswer> {
    const session = [...this.sessions.values()].find((s) => s.loginKey !== null && s.loginKey === key);
    const running = this.running;
    if (session === undefined || running === null || signal.aborted) return 'closed';
    const owner = this.loginOwner(session);
    if (owner === null || !this.asks(running.process, session, owner)) return 'closed';
    const record =
      owner.kind === 'turn'
        ? owner.turn
        : owner.kind === 'wake'
          ? owner.wake
          : owner.kind === 'run'
            ? session.runs.get(owner.runId)!
            : session.helperOwners.get(owner.childId)!;
    const calls = (this.loginCalls.get(record) ?? 0) + 1;
    this.loginCalls.set(record, calls);
    if (calls > LOGIN_ASKS_PER_TURN_MAX) return 'too_many';
    const id = randomUUID();
    const needles = this.cardNeedles();
    const interaction: LoginInteraction = {
      id,
      kind: 'login',
      toolCallId: `login-ask:${id}`,
      openedAt: this.now(),
      site: ask.site,
      tab: ask.tab,
      quote: ask.quote === null ? null : shownCut(ask.quote, LOGIN_QUOTE_MAX, needles),
      crossSite: ask.crossSite,
      title: ask.title,
      username: ask.username,
      vault: ask.vault,
      methods: [...ask.methods],
    };
    const answered = this.openInteraction(session, interaction, LOGIN_WITHDRAWN, owner, {
      session: session.id,
      id: interaction.toolCallId,
    });
    const timer = setTimeout(
      () => this.settleInteraction(session, id, LOGIN_WITHDRAWN, 'expired'),
      this.timings.loginAskMs,
    );
    const gone = (): void => this.settleInteraction(session, id, LOGIN_WITHDRAWN, 'cancelled');
    signal.addEventListener('abort', gone, { once: true });
    try {
      const result = await answered;
      return result === LOGIN_FILL ? 'fill' : result === LOGIN_DENY ? 'deny' : 'closed';
    } finally {
      clearTimeout(timer);
      signal.removeEventListener('abort', gone);
    }
  }

  /** What a sign-in card or fill of the session runs for: the typed turn, else the wake turn, else a live run. */
  private loginOwner(session: HostSession): Owner | null {
    if (session.turn !== null) return { kind: 'turn', turn: session.turn };
    if (session.wake !== null) return { kind: 'wake', wake: session.wake };
    const run = [...session.runs].find(([, r]) => !r.stopping)?.[0];
    return run === undefined ? null : { kind: 'run', runId: run };
  }

  /**
   * A `fill_login` of the session whose `mlx_logins` holds `key` runs for the owner its card would have: a signal that
   * owner's end or Stop aborts, so a fill the person's Fill once let go stops in MAIN then, not when the agent's own
   * cancel reaches the broker. Null when no session holds the key, or nothing runs that a card could open for: no
   * owner, or one Stop or its end already closed (a turn cancelling or recorded, a wake not running), so no tie is
   * made for an owner {@link closeOwned} has passed.
   */
  loginStop(key: string): AbortSignal | null {
    const session = [...this.sessions.values()].find((s) => s.loginKey !== null && s.loginKey === key);
    const owner = session === undefined ? null : this.loginOwner(session);
    const running = this.running;
    if (session === undefined || owner === null || running === null) return null;
    if (!this.asks(running.process, session, owner)) return null;
    const same = (other: Owner): boolean =>
      other.kind === 'turn'
        ? owner.kind === 'turn' && owner.turn === other.turn
        : other.kind === 'wake'
          ? owner.kind === 'wake' && owner.wake === other.wake
          : other.kind === 'run'
            ? owner.kind === 'run' && owner.runId === other.runId
            : owner.kind === 'helper' && owner.childId === other.childId;
    let kept = session.loginStops.find((entry) => same(entry.owner));
    if (kept === undefined) {
      kept = { owner, stop: new AbortController() };
      session.loginStops.push(kept);
    }
    return kept.stop.signal;
  }

  /**
   * The session whose `mlx_logins` holds `key` is {@link HostSession.peerLed}, so its `fill_login` starts no 1Password
   * read; true too when no session holds the key.
   */
  peerLed(key: string): boolean {
    const session = [...this.sessions.values()].find((s) => s.loginKey !== null && s.loginKey === key);
    return session === undefined || session.peerLed;
  }

  /** A paired peer leads the session now ({@link HostSession.peerLed}); false for a session the host does not hold. */
  peerLeads(sessionId: string): boolean {
    return this.sessions.get(sessionId)?.peerLed === true;
  }

  /**
   * A paired peer answers the session's open card `interactionId` (a question, a plan, a permission and its note, an MCP
   * form, a web or browser card): the session is {@link HostSession.peerLed} before the answer method runs, so before
   * anything reaches the agent, and stays so when that method then refuses the answer.
   */
  peerAnswers(sessionId: string, interactionId: string): void {
    const session = this.sessions.get(sessionId);
    if (session?.interactions.has(interactionId) === true) this.peerTakes(session);
  }

  /**
   * A paired peer changes the session's permission mode: the session is {@link HostSession.peerLed} before the change
   * takes effect, so work the change lets the host start (the PDF read after the turn) is the peer's.
   */
  peerSetsMode(sessionId: string): void {
    const session = this.sessions.get(sessionId);
    if (session !== undefined) this.peerTakes(session);
  }

  /** A paired peer has the session's say: its `fill_login` calls still running end with no fill. */
  private peerTakes(session: HostSession): void {
    session.peerLed = true;
    this.opts.logins?.peerTook(session.loginKey);
  }

  /** The person's answer to a sign-in card (Chat or Work): Fill once or Deny. */
  answerLogin(sessionId: string, interactionId: string, choice: 'fill' | 'deny'): void {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    if (session === undefined || open === undefined || open.interaction.kind !== 'login') {
      throw new InteractionError('not-found');
    }
    this.settleInteraction(session, interactionId, choice === 'fill' ? LOGIN_FILL : LOGIN_DENY, 'answered');
  }

  /** The web card is answered "not allowed": the agent skips the call, reads the note and goes on. */
  private denyWeb(
    session: HostSession,
    interactionId: string,
    open: OpenInteraction,
    reason: 'answered' | 'expired',
  ): void {
    const ask = this.webAsks.get(open.interaction);
    const note = ask === undefined ? null : webDeniedNote(ask.tool);
    const answer = note === null ? null : noteAnswer(REJECT_ONCE_OPTION_ID, note);
    if (note === null || answer === null) {
      this.settleInteraction(session, interactionId, open.withdrawn, reason);
      return;
    }
    this.settleInteraction(session, interactionId, answer, reason);
    if (open.callSession === session.id) this.opts.listener?.onWebDenied?.(session.id, note);
  }

  /**
   * The user's answer to a browser card (Chat or Work). `allow`: the call's grant, then `allow-once`; an `act` card
   * also allows its site until the owner ends (an `open` or `type` card covers only its own call). `deny`:
   * `reject-once` with the note, so the turn goes on; an `act` card's site is refused for the rest of the owner's turn.
   */
  answerBrowser(sessionId: string, interactionId: string, choice: 'allow' | 'deny'): void {
    const session = this.sessions.get(sessionId);
    const open = session?.interactions.get(interactionId);
    const ask = open === undefined ? undefined : this.browserAsks.get(open.interaction);
    if (session === undefined || open === undefined || open.interaction.kind !== 'browser' || ask === undefined) {
      throw new InteractionError('not-found');
    }
    if (choice === 'deny') {
      this.denyBrowser(session, interactionId, open, ask, 'answered');
      return;
    }
    if (isBrowserAct(ask.call) && (ask.tab === null || ask.tab !== this.actTab(session, ask.call))) {
      this.replacedBrowser(session, interactionId, open, 'answered');
      return;
    }
    const kind = open.interaction.ask;
    if (kind === 'act') this.browserOwner(session, ask.owner).origins.set(ask.origin, 'allow');
    this.grantBrowser(
      session,
      ask.owner,
      ask.toolCallId,
      ask.call,
      kind === 'open' ? null : ask.origin,
      ask.tab,
      ask.seen,
    );
    this.settleInteraction(session, interactionId, ALLOW_ONCE_ANSWER, 'answered');
  }

  /**
   * A click, type or press card whose tab is gone: refused with the note, no grant and no answer for its site, so the
   * agent takes a new list.
   */
  private replacedBrowser(
    session: HostSession,
    interactionId: string,
    open: OpenInteraction,
    reason: 'answered' | 'cancelled',
  ): void {
    const card = open.interaction;
    const canReject =
      card.kind !== 'permission' ||
      card.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
    const answer = canReject ? noteAnswer(REJECT_ONCE_OPTION_ID, BROWSER_TAB_REPLACED_NOTE) : null;
    this.settleInteraction(session, interactionId, answer ?? open.withdrawn, reason);
    if (answer !== null && open.callSession === session.id) {
      this.opts.listener?.onWebDenied?.(session.id, BROWSER_TAB_REPLACED_NOTE);
    }
  }

  /** An ordinary card of a browser act whose tab is gone: none was known, or it is not the tab the host knows now. */
  private actCardGone(session: HostSession, card: Interaction): boolean {
    if (!this.browserActCards.has(card)) return false;
    const tab = this.browserActCards.get(card) ?? null;
    return tab === null || tab !== (this.opts.browser?.refTab(session.id) ?? null);
  }

  /** The browser card is answered "not allowed": the agent skips the call, reads the note and goes on. */
  private denyBrowser(
    session: HostSession,
    interactionId: string,
    open: OpenInteraction,
    ask: BrowserAsk,
    reason: 'answered' | 'expired',
  ): void {
    const kind = open.interaction.kind === 'browser' ? open.interaction.ask : 'act';
    const note =
      kind === 'open'
        ? BROWSER_OPEN_DENIED_NOTE
        : kind === 'type'
          ? BROWSER_TYPE_DENIED_NOTE
          : browserActDeniedNote(originHost(ask.origin));
    if (kind === 'act') this.browserOwner(session, ask.owner).origins.set(ask.origin, 'deny');
    const answer = noteAnswer(REJECT_ONCE_OPTION_ID, note);
    this.settleInteraction(session, interactionId, answer ?? open.withdrawn, reason);
    if (answer !== null && open.callSession === session.id) this.opts.listener?.onWebDenied?.(session.id, note);
  }

  /**
   * Nobody can answer (the window is gone): every open permission request is denied, which ends a typed turn that
   * owns it as `denied`, every open web or browser card is denied with its note (the answer goes on without it), and
   * every other card is withdrawn (a sign-in card's agent reads `not_answered`).
   */
  denyOpen(): void {
    for (const session of this.sessions.values()) {
      for (const [id, open] of session.interactions) {
        const browser = this.browserAsks.get(open.interaction);
        if (open.interaction.kind === 'web') {
          this.denyWeb(session, id, open, 'expired');
        } else if (browser !== undefined) {
          this.denyBrowser(session, id, open, browser, 'expired');
        } else if (open.interaction.kind === 'permission') {
          const deny = open.interaction.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID);
          this.recordDenied(session, open.owner);
          const result = deny ? { outcome: { outcome: 'selected', optionId: REJECT_ONCE_OPTION_ID } } : open.withdrawn;
          this.settleInteraction(session, id, result, 'expired');
        } else {
          this.settleInteraction(session, id, open.withdrawn, 'expired');
        }
      }
    }
  }

  /** True while any session waits on the user. */
  hasOpenInteractions(): boolean {
    for (const s of this.sessions.values()) if (s.interactions.size > 0) return true;
    return false;
  }

  private settleInteraction(
    session: HostSession,
    interactionId: string,
    result: unknown,
    reason: 'answered' | 'cancelled' | 'expired',
  ): void {
    const open = session.interactions.get(interactionId);
    if (open === undefined) return;
    session.interactions.delete(interactionId);
    open.settle(result);
    this.opts.listener?.onInteractionClosed?.(session.id, interactionId, reason);
    this.mcpClosed(session, open.interaction, result, reason);
    this.emitState();
  }

  /** An MCP card closed: its history line, by the reply it got (an accept or a decline), else by why it closed. */
  private mcpClosed(
    session: HostSession,
    interaction: Interaction,
    result: unknown,
    reason: 'answered' | 'cancelled' | 'expired',
  ): void {
    const form = this.mcpForms.get(interaction);
    if (interaction.kind !== 'mcp-input' || form === undefined) return;
    const sent = result === MCP_DECLINE ? 'decline' : reason === 'answered' && result !== MCP_CANCEL ? 'accept' : null;
    const outcome = sent ?? (reason === 'expired' ? 'expired' : 'cancel');
    this.opts.listener?.onMcpClosed?.(session.id, { server: form.server, mode: interaction.mode, outcome });
  }

  /** The user opened a link card's page: its server may now say it is done. The oldest ids go past a few dozen. */
  private linkOpened(sessionId: string, elicitationId: string, server: string): void {
    const opened = (this.mcpOpened.get(sessionId) ?? []).filter(
      (o) => o.elicitationId !== elicitationId || o.server !== server,
    );
    opened.push({ server, elicitationId });
    this.mcpOpened.set(sessionId, opened.slice(-LINKS_OPENED_MAX));
  }

  /**
   * `_x.ai/mcp/elicit_complete`: a "finished in the browser" line, only for a page the user opened from this app in
   * this process's life, once, and only from the server that asked (any server that opened that id, oldest first, when
   * the agent names none).
   */
  private linkDone(params: unknown): void {
    const done = readElicitComplete(params);
    const opened = done === null ? undefined : this.mcpOpened.get(done.sessionId);
    if (done === null || opened === undefined) return;
    const at = opened.findIndex(
      (o) => o.elicitationId === done.elicitationId && (done.server === null || o.server === done.server),
    );
    if (at === -1) return;
    const { server } = opened[at]!;
    opened.splice(at, 1);
    this.opts.listener?.onMcpDone?.(done.sessionId, server);
  }

  async rename(sessionId: string, title: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    const running = this.running;
    if (session === undefined || !session.guarded || running === null) throw new AgentHostError('agent-crashed');
    if (this.isBusy(sessionId) || session.loading !== null) throw new AgentHostError('conversation-busy');
    const result = await this.call(
      running,
      '_x.ai/session/rename',
      { sessionId, title, cwd: session.cwd },
      ACP_TIMEOUTS['_x.ai/session/rename'],
    );
    if (!isSuccess(result)) throw new AgentHostError('agent-protocol-error');
  }

  /**
   * Ends a session on the agent: its tool servers stop, its files stay, and the host forgets it with its ledger and its
   * keys. It never starts the agent and never fails: a process that is gone holds nothing, and one that does not answer
   * in time stops its servers when it exits.
   */
  async closeSession(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (session === undefined) return;
    if (this.isBusy(sessionId)) throw new AgentHostError('conversation-busy');
    const { running } = this;
    const loaded = session.hot;
    this.drop(sessionId);
    if (running !== null && loaded) {
      try {
        const ms = ACP_TIMEOUTS['_x.ai/session/close'];
        await running.process.client.requestSoft('_x.ai/session/close', { sessionId }, ms);
      } catch (error) {
        if (error instanceof AcpSoftTimeoutError) error.late.catch(() => {});
      }
    }
    this.scheduleIdle();
  }

  /**
   * `_x.ai/session/delete`; starts the process when it is stopped (a Work delete always goes through the agent). A
   * Chat or Personal session not loaded in this process is in the fixed workspace of its mode.
   */
  async deleteSession(sessionId: string, cwd: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    // A schedule's Delete may be loading the session: a load beside the agent's delete can write it back.
    if (this.isWorking(sessionId) || (session?.deleting.size ?? 0) > 0) throw new AgentHostError('conversation-busy');
    const running = await this.ensureRunning();
    const sessionCwd = session?.cwd || (this.mode === 'work' ? cwd : await this.sessionCwd(undefined));
    const result = await this.call(
      running,
      '_x.ai/session/delete',
      { sessionId, cwd: sessionCwd },
      ACP_TIMEOUTS['_x.ai/session/delete'],
    );
    if (!isSuccess(result)) throw new AgentHostError('agent-protocol-error');
    this.recapDeleted(sessionId);
    this.forgetPerfMetrics(sessionId);
    this.drop(sessionId);
    void this.opts.browser?.closeTab(sessionId);
    this.scheduleIdle();
  }

  /** After a delete outside the agent (the session writer): the host forgets the session and its ledger file. */
  forgetSession(sessionId: string): void {
    this.recapDeleted(sessionId);
    this.forgetPerfMetrics(sessionId);
    this.drop(sessionId);
    void this.opts.browser?.closeTab(sessionId);
  }

  /**
   * Whether a conversation may be set to `modelId`: the engine serves it now, and the running agent, if any, lists it
   * or started before the engine served it. With no engine: whether the running agent lists it.
   */
  async offers(modelId: string): Promise<boolean> {
    const endpoint = await this.opts.readEndpoint();
    const running = this.running;
    if (endpoint === null) return running !== null && listsModel(running, modelId);
    if (!servesChatModel(endpoint, modelId)) return false;
    return running === null || listsModel(running, modelId) || !running.catalog.has(modelId);
  }

  /** The engine serves `modelId`, which `running` does not list, and did not when it started: a new process lists it. */
  private async servedSince(running: Running, modelId: string): Promise<boolean> {
    if (running.catalog.has(modelId)) return false;
    const endpoint = await this.opts.readEndpoint();
    return endpoint !== null && servesChatModel(endpoint, modelId);
  }

  /**
   * `session/set_model` between turns, confirmed by `_x.ai/session/info`. A model the agent was never told of is taken
   * with no call: the next message, or the next op that loads the session, starts a new agent for it.
   */
  async setModel(sessionId: string, modelId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    const running = this.running;
    if (session === undefined || !session.guarded || running === null) throw new AgentHostError('agent-crashed');
    if (this.engineBusy(sessionId) || session.loading !== null) throw new AgentHostError('conversation-busy');
    if (!listsModel(running, modelId)) {
      if (await this.servedSince(running, modelId)) return;
      throw new AgentHostError('model-unavailable');
    }
    // The agent keeps or drops the level by the new model's list; its `config_option_update` says which.
    session.efforts = null;
    session.effort = null;
    session.switchingModel += 1;
    this.clearIdle();
    this.syncMemoryGuardActive();
    let switched = false;
    try {
      try {
        await this.call(running, 'session/set_model', { sessionId, modelId }, ACP_TIMEOUTS['session/set_model']);
      } catch (error) {
        if (error instanceof AcpRpcError) throw new AgentHostError('model-unavailable');
        throw error;
      }
      const info = readSessionInfo(
        await this.call(running, '_x.ai/session/info', { sessionId }, ACP_TIMEOUTS['_x.ai/session/info']),
      );
      if (info?.model !== modelId) throw new AgentHostError('model-unavailable');
      session.modelId = modelId;
      switched = true;
    } finally {
      if (this.running === running) {
        session.switchingModel = Math.max(0, session.switchingModel - 1);
        if (!switched && session.switchingModel === 0) {
          void this.syncBrowserImages(running, session, session.modelId);
          this.idleStep();
        }
      }
    }
    await this.syncBrowserImages(running, session, modelId);
    if (this.running === running && session.switchingModel === 0) this.idleStep();
  }

  /**
   * The Context panel's facts: `_x.ai/session/info` for a session loaded and guarded in the running process, under a
   * soft deadline (a miss leaves the agent alive). Null when it is not loaded (a panel never starts or loads the agent)
   * and when the read fails. Answers while a turn runs too.
   */
  async contextInfo(sessionId: string): Promise<SessionInfoFacts | null> {
    const session = this.sessions.get(sessionId);
    const running = this.running;
    if (session === undefined || running === null || !session.hot || !session.guarded) return null;
    try {
      return readSessionInfo(
        await running.process.client.requestSoft('_x.ai/session/info', { sessionId }, this.timings.contextInfoMs),
      );
    } catch {
      return null;
    }
  }

  /** The commands the session may send, as the page lists them; null while its session holds no list. */
  commandsOf(sessionId: string): CommandView[] | null {
    const commands = this.sessions.get(sessionId)?.commands ?? null;
    return commands === null ? null : allowedCommands(this.mode, commands);
  }

  /** The agent's command list of the session for the allow rule, once the pull after its load settled; null: none. */
  async agentCommands(sessionId: string): Promise<AgentCommand[] | null> {
    const session = this.sessions.get(sessionId);
    if (session === undefined) return null;
    if (session.commandsPull !== null) await session.commandsPull;
    return session.commands;
  }

  /** Work: `_x.ai/commands/list` after a load, soft; a miss keeps what the session has. */
  private pullCommands(running: Running, session: HostSession): void {
    session.commandsPull = running.process.client
      .requestSoft('_x.ai/commands/list', { sessionId: session.id }, this.timings.commandsListMs)
      .then(
        (result) => {
          const rows = readCommandList(result);
          if (rows !== null && this.running === running && this.sessions.get(session.id) === session) {
            this.setCommands(session, readCommands(withoutAppWorkflow(rows, this.appWorkflow)));
          }
        },
        () => {},
      );
  }

  /**
   * Before a prompt: the conversation's thinking level, stepped to one the model lists as the page shows it (else the
   * model's default), goes to the agent when the session holds another, through `session/set_config_option` (soft).
   * Nothing for a model with no levels. A refusal, a miss or a level the session does not offer gives the
   * `thinking-not-set` notice and the turn goes on; a late OK still records the level. A set that took, or a session
   * that already holds the level, clears the notice.
   */
  private async applyEffort(running: Running, session: HostSession, level: ThinkingLevel | undefined): Promise<void> {
    const thinking = modelThinking(running.models.find((m) => m.modelId === session.modelId)?.efforts ?? null);
    if (thinking === null) return;
    const wanted = stepLevel(level, thinking);
    if (wanted === session.effort) {
      this.opts.listener?.onNoticeCleared?.(session.id, 'thinking-not-set');
      return;
    }
    if (session.efforts !== null && !session.efforts.includes(wanted)) {
      this.effortMissed(session);
      return;
    }
    const took = (reply: unknown): boolean => {
      if (this.running !== running || this.sessions.get(session.id) !== session) return false;
      const now = readEffortConfig(isRecord(reply) ? reply.configOptions : null);
      session.efforts = now?.ids ?? session.efforts;
      session.effort = now?.current ?? wanted;
      return session.effort === wanted;
    };
    try {
      const reply = await running.process.client.requestSoft(
        'session/set_config_option',
        { sessionId: session.id, configId: EFFORT_CONFIG_ID, value: wanted },
        this.timings.effortSetMs,
      );
      if (took(reply)) this.opts.listener?.onNoticeCleared?.(session.id, 'thinking-not-set');
      else this.effortMissed(session);
    } catch (error) {
      if (error instanceof AcpSoftTimeoutError) void error.late.then(took, () => false);
      this.effortMissed(session);
    }
  }

  private effortMissed(session: HostSession): void {
    if (this.sessions.get(session.id) !== session) return;
    this.opts.listener?.onNotice?.(session.id, { code: 'thinking-not-set', tone: 'warning' });
  }

  /** The session's list from the agent; a Work page hears of it when the rows it may send changed (Chat sends none). */
  private setCommands(session: HostSession, commands: AgentCommand[]): void {
    const before = session.commands === null ? null : JSON.stringify(allowedCommands(this.mode, session.commands));
    session.commands = commands;
    const view = allowedCommands(this.mode, commands);
    if (this.mode === 'work' && JSON.stringify(view) !== before) this.opts.listener?.onCommands?.(session.id, view);
  }

  /**
   * Compact now: `_x.ai/compact_conversation` for the session, loaded first when it is cold. Throws `conversation-busy`
   * while a turn, engine work or another op is live. The wait line shows from this call on (a manual run sends no
   * `auto_compact_started`). No deadline: the run ends by its reply, Stop or the agent's exit, and `done` gives how; a
   * start, load, guard or engine failure before the request is `failed`, a cold load past its soft deadline
   * `load-slow`. Throws `engine-lost` while the engine
   * restarted under commands or monitors: loading would restart the agent and stop them.
   */
  compact(sessionId: string, load: LoadInput, tokensBefore: number | null): { done: Promise<CompactOutcome> } {
    if (this.closed) throw new AgentHostError('agent-crashed');
    const existing = this.sessions.get(sessionId);
    if (this.engineBusy(sessionId) || existing?.creating === true || (existing?.recap ?? null) !== null) {
      throw new AgentHostError('conversation-busy');
    }
    if (this.lostTasks()) throw new AgentHostError('engine-lost');
    const session = existing ?? this.register(sessionId, load.cwd ?? '', load.modelId, false);
    if (!session.guarded) this.seedLedger(session, load.entries);
    const op: OpRecord = { kind: 'compact', sent: false, stopping: false };
    session.op = op;
    this.clearIdle();
    this.syncMemoryGuardActive();
    session.compaction = {
      phase: 'running',
      startedAt: this.now(),
      ...(tokensBefore === null ? {} : { tokensBefore }),
    };
    this.opts.listener?.onCompaction?.(session.id, { ...session.compaction });
    this.emitState();
    const done = this.runCompact(session, op, load).then((end) => {
      if (session.op === op) session.op = null;
      this.endCompaction(session, end);
      this.emitState();
      this.idleStep();
      return end;
    });
    return { done };
  }

  /**
   * Rewind: `_x.ai/rewind/execute` with `force` and `mode` always sent, the session loaded first when it is cold. A
   * rewind that puts files back first asks for the dry run again: the agent's commit overwrites every file it finds
   * changed, so one that changed since the plan without the plan showing it so ends it `changed`. A rewind that removes
   * conversation then stops the removed part's commands and monitors (`teardown`: no wake) and deletes its schedules;
   * one that fails refuses the rewind. One that does both and stopped anything asks for the dry run once more after the
   * stops, as the stopped work ran until then. A file of the dry run the commit did not put back ends it `partial`.
   * The dry run and the commit have no deadline and are never killed by the host: a kill mid-restore leaves the files
   * half put back. The op holds the session until the reply or the agent's exit. Throws `conversation-busy` while a
   * turn, engine work or another op is live, and `engine-lost` while the engine restarted under commands or monitors.
   */
  rewind(sessionId: string, load: LoadInput, input: RewindInput): { done: Promise<RewindHostEnd> } {
    if (this.closed) throw new AgentHostError('agent-crashed');
    const existing = this.sessions.get(sessionId);
    if (this.engineBusy(sessionId) || existing?.creating === true || (existing?.recap ?? null) !== null) {
      throw new AgentHostError('conversation-busy');
    }
    if (this.lostTasks()) throw new AgentHostError('engine-lost');
    const session = existing ?? this.register(sessionId, load.cwd ?? '', load.modelId, false);
    if (!session.guarded) this.seedLedger(session, load.entries);
    const op: OpRecord = { kind: 'rewind', sent: false, stopping: false };
    session.op = op;
    this.clearIdle();
    this.syncMemoryGuardActive();
    this.emitState();
    const done = this.runRewind(session, op, load, input).then((end) => {
      if (session.op === op) session.op = null;
      this.emitState();
      this.idleStep();
      return end;
    });
    return { done };
  }

  /**
   * Work: a rewind's dry run, `_x.ai/rewind/execute` with `force: false` and `mode: all` always sent, the session loaded
   * first when it is cold. The agent changes nothing and names the files a restore to `target` puts back, each clean or
   * changed outside it since it wrote it. It sets no op: a message sent meanwhile makes the plan stale instead. Soft: a
   * miss throws `agent-slow`, the agent lives and the late reply is dropped; a cold load past its soft deadline throws
   * `load-slow`. Throws like {@link rewind}, and `agent-protocol-error` for an error reply.
   */
  async rewindPreview(sessionId: string, load: LoadInput, target: number): Promise<RewindPreview> {
    if (this.closed) throw new AgentHostError('agent-crashed');
    const existing = this.sessions.get(sessionId);
    if (this.engineBusy(sessionId) || existing?.creating === true || (existing?.recap ?? null) !== null) {
      throw new AgentHostError('conversation-busy');
    }
    if (this.lostTasks()) throw new AgentHostError('engine-lost');
    const session = existing ?? this.register(sessionId, load.cwd ?? '', load.modelId, false);
    const caller: OpRecord = { kind: 'rewind', sent: false, stopping: false };
    session.previews.add(caller);
    this.clearIdle();
    try {
      await this.prepared(load);
      const loaded = await this.ensureLoaded(session, load, caller, () => false);
      if (loaded === null) throw new AgentHostError('agent-crashed');
      if ('refused' in loaded) throw new AgentHostError(loaded.refused);
      let reply: unknown;
      try {
        reply = await loaded.running.process.client.requestSoft(
          '_x.ai/rewind/execute',
          { sessionId: session.id, targetPromptIndex: target, force: false, mode: REWIND_MODES.all },
          this.timings.rewindPreviewMs,
        );
      } catch (error) {
        if (error instanceof AcpSoftTimeoutError) {
          error.late.catch(() => {});
          throw new AgentHostError('agent-slow');
        }
        if (error instanceof AcpRpcError) throw new AgentHostError('agent-protocol-error');
        throw new AgentHostError('agent-crashed');
      }
      const preview = readRewindResult(reply);
      if (preview === null) throw new AgentHostError('agent-protocol-error');
      // A dry run names an error for a target past the agent's prompts, and for conflicts (which it lists).
      if (preview.error && preview.files.every((file) => file.state === 'clean')) return { refused: true };
      return { files: preview.files };
    } finally {
      session.previews.delete(caller);
      this.idleStep();
    }
  }

  /**
   * Fork: `_x.ai/session/fork` copies the session on disk into a new one that is not loaded (its summary names it a
   * `fork` of this one); with `target`, up to and including that prompt and its answer. Both folders are the session's
   * own and no model is named. Starts a stopped agent and loads nothing. Resolves to the copy's session id. Soft: a
   * miss throws `agent-slow` and leaves the agent alive; a late reply that names a copy goes to `onForkLanded`. Throws
   * `conversation-busy` while a turn, engine work, another op or a recap is live, `engine-lost` while the engine
   * restarted under commands or monitors, `agent-protocol-error` for an error reply.
   */
  async fork(sessionId: string, load: LoadInput, target: number | null): Promise<string> {
    if (this.closed) throw new AgentHostError('agent-crashed');
    const existing = this.sessions.get(sessionId);
    if (this.engineBusy(sessionId) || existing?.creating === true || (existing?.recap ?? null) !== null) {
      throw new AgentHostError('conversation-busy');
    }
    if (this.lostTasks()) throw new AgentHostError('engine-lost');
    const session = existing ?? this.register(sessionId, load.cwd ?? '', load.modelId, false);
    const op: OpRecord = { kind: 'fork', sent: false, stopping: false };
    session.op = op;
    this.clearIdle();
    this.syncMemoryGuardActive();
    this.emitState();
    try {
      await this.prepared(load);
      const running = await this.ensureRunning(op);
      const cwd = session.cwd !== '' ? session.cwd : await this.sessionCwd(this.mode === 'work' ? '' : undefined);
      const params = {
        sourceSessionId: sessionId,
        sourceCwd: cwd,
        newCwd: cwd,
        ...(target === null ? {} : { targetPromptIndex: target }),
      };
      op.sent = true;
      let reply: unknown;
      try {
        reply = await running.process.client.requestSoft('_x.ai/session/fork', params, this.timings.forkMs);
      } catch (error) {
        if (error instanceof AcpSoftTimeoutError) {
          error.late.then(
            (late) => {
              const landed = readForkResult(late);
              if (landed !== null && !this.closed) this.opts.listener?.onForkLanded?.(sessionId, landed.sessionId);
              else if (!this.closed) this.opts.listener?.onForkFailed?.(sessionId);
            },
            () => {
              if (!this.closed) this.opts.listener?.onForkFailed?.(sessionId);
            },
          );
          throw new AgentHostError('agent-slow');
        }
        if (error instanceof AcpRpcError) throw new AgentHostError('agent-protocol-error');
        throw new AgentHostError('agent-crashed');
      }
      const copy = readForkResult(reply);
      if (copy === null) throw new AgentHostError('agent-protocol-error');
      return copy.sessionId;
    } finally {
      if (session.op === op) session.op = null;
      this.emitState();
      this.idleStep();
    }
  }

  /**
   * Recap: `_x.ai/recap` with `auto: false` (the app never asks for an automatic one), the session loaded first when it
   * is cold. The agent acks at once and later sends one `session_recap` (the row) or `session_recap_unavailable`. The
   * wait shows from this call on and `done` gives how it ended: `shown`; `none` (unavailable, no ack in time, or no
   * line within {@link RECAP_WAIT_MS}); `off` (recaps are off in the agent's settings); `cancelled` (a typed message
   * started a turn, which makes the agent drop the recap); `failed` (the start, load, guard or ack failed, or the agent
   * exited); `load-slow` (the cold load passed its soft deadline). Throws `conversation-busy` while a turn, a wake, a history op or another recap is live, and `engine-lost`
   * while the engine restarted under commands or monitors: loading would restart the agent and stop them.
   */
  recap(sessionId: string, load: LoadInput): { done: Promise<RecapEnd> } {
    if (this.closed) throw new AgentHostError('agent-crashed');
    const existing = this.sessions.get(sessionId);
    if (this.isBusy(sessionId) || existing?.creating === true || (existing?.recap ?? null) !== null) {
      throw new AgentHostError('conversation-busy');
    }
    if (this.lostTasks()) throw new AgentHostError('engine-lost');
    const session = existing ?? this.register(sessionId, load.cwd ?? '', load.modelId, false);
    if (!session.guarded) this.seedLedger(session, load.entries);
    let settle: (end: RecapEnd) => void = () => {};
    const done = new Promise<RecapEnd>((resolve) => {
      settle = resolve;
    });
    const wait: RecapWait = { startedAt: this.now(), timer: null, settle };
    session.recap = wait;
    this.clearIdle();
    this.syncMemoryGuardActive();
    this.opts.listener?.onRecap?.(session.id, { startedAt: wait.startedAt });
    void this.runRecap(session, wait, load);
    return { done };
  }

  /** Private data sources this session has read (live flag or broker read flag). */
  sessionReadSources(sessionId: string): { mail: boolean; imessage: boolean } {
    const session = this.sessions.get(sessionId);
    if (session === undefined) return { mail: false, imessage: false };
    return {
      mail: session.mailRead || (this.opts.gmail?.hasReadMail?.(session.gmailKey) ?? false),
      imessage: session.imessageRead || (this.opts.imessage?.hasReadPrivate?.(session.imessageKey) ?? false),
    };
  }

  /** The address ledger again from the entries a rewind kept: the cut part's addresses are no longer allowed. */
  rebuildLedger(sessionId: string, entries: readonly TranscriptEntry[]): void {
    const session = this.sessions.get(sessionId);
    if (session === undefined) return;
    session.ledgerEpoch += 1;
    session.ledger = new AddressLedger();
    session.mailRead = false;
    session.imessageRead = false;
    session.gateGrants = [];
    this.seedLedger(session, entries);
    this.seedSubagentHistorySync(session, entries);
    if (!session.mailRead) this.opts.gmail?.clearMailRead?.(session.gmailKey);
    if (!session.imessageRead) this.opts.imessage?.clearPrivateRead?.(session.imessageKey);
    this.writeGate(session);
    this.syncWebGuardFlag();
  }

  /** The live session of an `mlx_browser` key of this host: its conversation and model; null when none has it. */
  browserSession(key: string): { conv: string; modelId: string } | null {
    const session = this.browserKeySession(key);
    return session === null ? null : { conv: session.id, modelId: session.modelId };
  }

  /** `browser_open` of an address not on this computer: the session's address ledger allows it. */
  browserAllowsOpen(key: string, url: string): boolean {
    return this.browserKeySession(key)?.ledger.allowsBrowserOpen(url) === true;
  }

  /** A browser result showed this page address, or held this read part: it joins the session's address ledger. */
  browserLedgerAdd(key: string, add: LedgerAdd): void {
    const session = this.browserKeySession(key);
    if (session === null) return;
    learnBrowser(session.ledger, add);
    this.saveLedger(session);
  }

  /** Chat: a call of the typed turn `owner` waits while the user has the tab (`on`), or no longer waits. */
  browserHoldCap(key: string, owner: string, on: boolean): void {
    const session = this.browserKeySession(key);
    const turn = session?.turn ?? null;
    if (session === null || turn === null || turn.turnId !== owner) return;
    this.holdCap(session, turn, on);
  }

  /**
   * The agent-bar Stop or the tab's close stopped `owner`: each of its open browser cards closes (in Work also the
   * ordinary cards of the session's own browser requests), its request refused with the stop note and no grant (the
   * turn goes on and its cap hold ends), and until the owner ends its browser requests are refused the same way, with
   * no card. Live standalone helpers in this session are also marked stopped in the host and broker; an explicit Peek
   * Stop (`reason === null`) additionally stops every other live actor (`session.turn`, `session.wake`, and live
   * `session.runs`), while a tab close (`reason !== null`) stops `session.turn` / `session.wake` only when `owner` is
   * a helper so an unrelated turn can re-snapshot on a new tab. A helper's ordinary card stays: its call answers
   * `stopped` at the broker.
   */
  browserStopped(key: string, owner: string, reason: string | null = null): void {
    const session = this.browserKeySession(key);
    if (session === null) return;
    const stopOwner = (target: string, notifyBroker: boolean): void => {
      const state = this.browserOwner(session, target);
      state.stopped = true;
      state.stopReason = reason;
      if (notifyBroker) this.opts.browser?.stopOwner?.(session.browserKey, target, reason);
      for (const [id, open] of session.interactions) {
        const card = open.interaction;
        if ((this.browserAsks.get(card)?.owner ?? this.ownBrowserCards.get(card)) !== target) continue;
        const canReject =
          card.kind !== 'permission' ||
          card.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
        const answer = canReject ? noteAnswer(REJECT_ONCE_OPTION_ID, BROWSER_STOPPED_NOTE) : null;
        this.settleInteraction(session, id, answer ?? open.withdrawn, 'cancelled');
        if (answer !== null) this.opts.listener?.onWebDenied?.(session.id, BROWSER_STOPPED_NOTE);
      }
    };
    stopOwner(owner, false);
    for (const [childId, entry] of session.helperOwners) {
      delete entry.inheritedParentStop;
      const helperOwner = helperOwnerId(childId);
      if (helperOwner === owner) continue;
      stopOwner(helperOwner, true);
    }
    const peekStop = reason === null;
    if (peekStop || owner.startsWith('helper:')) {
      if (session.turn !== null && session.turn.turnId !== owner) {
        stopOwner(session.turn.turnId, true);
      }
      if (session.wake !== null && session.wake.turnId !== owner) {
        stopOwner(session.wake.turnId, true);
      }
    }
    if (peekStop) {
      for (const runId of session.runs.keys()) {
        const runOwner = runOwnerId(runId);
        if (runOwner !== owner) stopOwner(runOwner, true);
      }
    }
  }

  /**
   * MAIN closed the conversation's tab: each open click, type or press card closes, an ordinary one included,
   * refused with the note and no grant, whoever owns it.
   */
  browserTabClosed(conv: string): void {
    const session = this.sessions.get(conv);
    if (session === undefined) return;
    for (const [childId, entry] of session.helperOwners) {
      delete entry.inheritedParentStop;
      const helperOwner = helperOwnerId(childId);
      const state = this.browserOwner(session, helperOwner);
      state.stopped = true;
      state.stopReason = TAB_CLOSED_REASON;
      this.opts.browser?.stopOwner?.(session.browserKey, helperOwner, TAB_CLOSED_REASON);
    }
    for (const [id, open] of session.interactions) {
      const ask = this.browserAsks.get(open.interaction);
      if ((ask !== undefined && isBrowserAct(ask.call)) || this.browserActCards.has(open.interaction)) {
        this.replacedBrowser(session, id, open, 'cancelled');
      }
    }
  }

  /** A browser request of an owner MAIN stopped: refused with the stop note, no grant and no card; null for others. */
  private stoppedBrowser(session: HostSession, owner: string, req: PermissionRequest): Record<string, unknown> | null {
    if (session.browserOwners.get(owner)?.stopped !== true) return null;
    const canReject = req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
    const answer = canReject ? noteAnswer(REJECT_ONCE_OPTION_ID, BROWSER_STOPPED_NOTE) : null;
    if (answer === null) return PERMISSION_CANCELLED;
    this.opts.listener?.onWebDenied?.(session.id, BROWSER_STOPPED_NOTE);
    return answer;
  }

  /**
   * A click, type or press of `owner` on a site the user refused for it in this turn: refused again with the deny
   * note and no card, as {@link browserDecided} refuses it; null for any other call.
   */
  private refusedSite(
    session: HostSession,
    owner: string,
    req: PermissionRequest,
    call: BrowserCall | null,
  ): Record<string, unknown> | null {
    const decision = decideBrowserPermission(call, this.browserFacts(session, owner, 'ask'));
    if (decision.kind !== 'deny') return null;
    const canReject = req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
    const answer = canReject ? noteAnswer(REJECT_ONCE_OPTION_ID, decision.note) : null;
    if (answer === null) return PERMISSION_CANCELLED;
    this.opts.listener?.onWebDenied?.(session.id, decision.note);
    return answer;
  }

  private browserKeySession(key: string): HostSession | null {
    for (const session of this.sessions.values()) if (session.browserKey === key) return session;
    return null;
  }

  /**
   * Broker callback: the live session holding `gmailKey` just answered a Gmail search or thread read (fires before the
   * socket reply reaches `mlx_gmail`), so web consent, Work's per-session gate file, and `<workGuard>/ask-web` are
   * armed first. Returns `false` when the gate file could neither be locked nor removed (fail closed).
   */
  markMailReadByKey(gmailKey: string): boolean {
    for (const session of this.sessions.values()) {
      if (session.gmailKey === gmailKey) {
        return this.markMailRead(session);
      }
    }
    return true;
  }

  /**
   * Broker callback: the live session holding `imessageKey` just answered an iMessage read (fires before the socket
   * reply reaches `mlx_imessage`), so web consent, Work's per-session gate file, and `<workGuard>/ask-web` are armed
   * first. Returns `false` when the gate file could neither be locked nor removed (fail closed).
   */
  markIMessageReadByKey(imessageKey: string): boolean {
    for (const session of this.sessions.values()) {
      if (session.imessageKey === imessageKey) {
        return this.markIMessageRead(session);
      }
    }
    return true;
  }

  /**
   * Personal, before the host answers a call of a session with text of the user's accounts: the session is marked first.
   * False: the text must not go out. A run was marked before it began.
   */
  readsAccount(key: string, isPrivate: boolean): boolean {
    for (const session of this.sessions.values()) {
      if (session.gmailKey !== key && session.imessageKey !== key && session.githubKey !== key) continue;
      if (session.run === null && this.personal?.readsAccount({ sessionId: session.id, isPrivate }) !== true) {
        return false;
      }
      session.hasRead = true;
      return true;
    }
    return false;
  }

  /**
   * Work: syncs every live Work session's `MLX_WEB_GATE` file and `<workGuard>/ask-web` with current `mailRead` /
   * `imessageRead` and `askBeforeWeb` state. Silent (session absent from `ask-web`) otherwise so user `PreToolUse`
   * hooks keep working.
   */
  syncWebGuard(): void {
    if (this.mode !== 'work') return;
    for (const session of this.sessions.values()) {
      if (session.gateFile !== null) this.writeGate(session);
    }
    this.syncWebGuardFlag();
  }

  private sessionWebConsentSources(session: HostSession): Array<'gmail' | 'imessage'> {
    const mailRead = session.mailRead || (this.opts.gmail?.hasReadMail?.(session.gmailKey) ?? false);
    const imsgRead = session.imessageRead || (this.opts.imessage?.hasReadPrivate?.(session.imessageKey) ?? false);
    const sources: Array<'gmail' | 'imessage'> = [];
    if (mailRead && (this.opts.gmail?.asksBeforeWeb() ?? true)) sources.push('gmail');
    if (imsgRead && (this.opts.imessage?.asksBeforeWeb() ?? true)) sources.push('imessage');
    return sources;
  }

  private sessionNeedsWebAsk(session: HostSession): boolean {
    return this.sessionWebConsentSources(session).length > 0;
  }

  private syncWebGuardFlag(): void {
    if (this.mode !== 'work') return;
    if (this.closed) {
      writeWorkWebGuardFlag(this.opts.paths, []);
      return;
    }
    const active = new Set<HostSession>();
    const ids: string[] = [];
    for (const session of this.sessions.values()) {
      if (this.sessionNeedsWebAsk(session) && this.hasWorkWeb(session)) {
        active.add(session);
        ids.push(session.id);
      }
    }
    if (active.size > 0) {
      for (const [childId, parent] of this.children) {
        if (active.has(parent)) ids.push(childId);
      }
    }
    writeWorkWebGuardFlag(this.opts.paths, ids);
  }

  private writeGate(session: HostSession): boolean {
    if (session.gateFile === null) return true;
    const needsAsk = this.sessionNeedsWebAsk(session);
    if (!needsAsk) {
      session.gateGrants = [];
      return saveGateFile(session.gateFile, { mode: 'open' });
    }
    const grants: WebGateGrant[] = session.gateGrants.map(({ id, tool, sig }) => ({ id, tool, sig }));
    if (saveGateFile(session.gateFile, { mode: 'ask', grants })) return true;
    // Fail closed: removing the gate file makes `mlx_web` read null and block every web call.
    removeLedgerFile(session.gateFile);
    return false;
  }

  private revokeGateGrant(session: HostSession, callId: string): void {
    if (session.gateGrants.length === 0) return;
    const next = session.gateGrants.filter((g) => g.callId !== callId);
    if (next.length === session.gateGrants.length) return;
    session.gateGrants = next;
    this.writeGate(session);
  }

  private revokeOwnedGrants(session: HostSession, match: (owner: Owner) => boolean): void {
    if (session.gateGrants.length === 0) return;
    const idle =
      session.runs.size === 0 && session.turn === null && session.wake === null && session.helperOwners.size === 0;
    const next = idle ? [] : session.gateGrants.filter((g) => !match(g.owner));
    if (next.length === session.gateGrants.length) return;
    session.gateGrants = next;
    this.writeGate(session);
  }

  private pruneGateGrantForUpdate(session: HostSession, update: Record<string, unknown>, hasWebResult: boolean): void {
    if (session.gateGrants.length === 0) return;
    if (update.sessionUpdate !== 'tool_call_update' && update.sessionUpdate !== 'tool_call') return;
    const callId = typeof update.toolCallId === 'string' ? update.toolCallId : null;
    if (callId === null) return;
    const status = update.status;
    const terminal = status === 'completed' || status === 'failed' || status === 'cancelled';
    if (terminal || hasWebResult) this.revokeGateGrant(session, callId);
  }

  private markMailRead(session: HostSession): boolean {
    session.mailRead = true;
    const gateOk = this.writeGate(session);
    this.syncWebGuardFlag();
    if (!this.hasWorkWeb(session)) return true;
    return gateOk || session.gateFile === null || !existsSync(session.gateFile);
  }

  private markIMessageRead(session: HostSession): boolean {
    session.imessageRead = true;
    const gateOk = this.writeGate(session);
    this.syncWebGuardFlag();
    if (!this.hasWorkWeb(session)) return true;
    return gateOk || session.gateFile === null || !existsSync(session.gateFile);
  }

  /** Control Panel exit: cancel every turn, then the stop ladder. The host takes no more work. */
  async close(): Promise<void> {
    this.closed = true;
    this.running?.memoryGuard?.stop();
    this.retiring?.memoryGuard?.stop();
    this.syncWebGuardFlag();
    this.clearIdle();
    this.watches?.clear();
    for (const s of this.sessions.values()) {
      if (s.activityTimer !== null) clearTimeout(s.activityTimer);
      s.activityTimer = null;
      if (s.recap?.timer != null) clearTimeout(s.recap.timer);
      clearStopTimers(s);
      clearRunStateTimers(s);
      if (s.turn !== null) this.cancelTurn(s, 'app-closed');
    }
    await Promise.all([this.abandonLaunch(), this.stopProcess()]);
    for (const s of this.sessions.values()) {
      removeLedgerFile(s.ledgerFile);
      removeLedgerFile(s.gateFile);
    }
    this.state = 'stopped';
  }

  // ── process lifecycle ──────────────────────────────────────────────────────────────────────────────────────────

  /**
   * `caller`: the turn, op or recap asking, which does not count as work in flight on a stale process. `sends`: the
   * user's message asks; with the engine lost, its commands and monitors do not hold the old process. `modelId`: the
   * model asked for. One the engine began to serve after the running process started needs a new process: the old one
   * is stopped when nothing but `caller` works in it and no run waits on the person, which only it can resume; else the
   * call is refused with `agent-busy`. A background run of Personal ends for it first.
   */
  private async ensureRunning(caller?: Caller, sends = false, modelId?: string): Promise<Running> {
    for (;;) {
      if (this.closed || this.clearing) throw new AgentHostError('agent-crashed');
      // Off, or its store does not open: nothing in its folder is written.
      if (this.mode === 'personal' && this.personal?.serves() !== true) throw new AgentHostError('agent-crashed');
      if (this.state === 'failed') throw new AgentHostError('agent-failed');
      if (this.state === 'blocked' && this.failure?.code === 'agent-incompatible') {
        throw new AgentHostError('agent-incompatible');
      }
      const running = this.running;
      if (running !== null) {
        const newModel =
          modelId !== undefined && !listsModel(running, modelId) && (await this.servedSince(running, modelId));
        if (this.running !== running) continue;
        const softStale = !this.stale && this.isSoftStale();
        if (!this.stale && !softStale && !newModel) return running;
        const held = this.hasWork(caller, !(sends && this.engineLost));
        if (newModel && held && (await this.runMadeWay(caller))) continue;
        if (newModel && (held || this.wakeComes() || this.runWaits())) throw new AgentHostError('agent-busy');
        if (held) return running;
        if (softStale && !newModel && (this.wakeComes() || this.softRestartWaits())) return running;
        await this.stopProcess(caller);
        if (this.running !== null) continue;
      }
      if (this.retiring !== null) {
        await this.retiring.process.exited;
        continue;
      }
      if (this.starting === null) {
        this.starting = this.launch().finally(() => {
          this.starting = null;
        });
      }
      return this.starting;
    }
  }

  /** Personal: the user's message ends the background run that is on the agent. False: no run was, or it did not end. */
  private async runMadeWay(caller?: Caller): Promise<boolean> {
    if (this.mode !== 'personal' || !this.isRunLive() || this.isOfRun(caller)) return false;
    await this.personal?.makeWay();
    return !this.isRunLive();
  }

  private isRunLive(): boolean {
    return [...this.creates].some((create) => create.run) || [...this.sessions.values()].some((s) => s.run !== null);
  }

  private isOfRun(caller?: Caller): boolean {
    if (caller === undefined) return false;
    if ('create' in caller) return caller.run;
    return [...this.sessions.values()].some((s) => s.run !== null && s.turn === caller);
  }

  private async launch(): Promise<Running> {
    const generation = this.generation;
    this.state = 'starting';
    this.failure = null;
    this.stale = false;
    this.staleSoon = false;
    this.engineLost = false;
    this.emitState();
    try {
      let running: Running | null = null;
      for (let attempt = 0; running === null; attempt++) {
        if (generation !== this.generation) throw new AgentHostError('agent-crashed');
        running = await this.spawnOnce(attempt);
      }
      if (generation !== this.generation) {
        running.memoryGuard?.stop();
        await running.process.stop(this.timings.stopEofMs, this.timings.stopTermMs);
        throw new AgentHostError('agent-crashed');
      }
      this.running = running;
      running.memoryGuard?.setActive(this.isMemoryGuardActive());
      running.memoryGuard?.start();
      this.state = 'ready';
      this.emitState();
      return running;
    } catch (error) {
      if (generation !== this.generation)
        throw error instanceof AgentHostError ? error : new AgentHostError('agent-crashed');
      const code = error instanceof AgentHostError ? error.code : 'agent-crashed';
      const blocking = code === 'agent-incompatible';
      this.state = blocking ? 'blocked' : code === 'agent-protocol-error' ? 'crashed' : 'stopped';
      this.failure = chatFailure(code);
      this.emitState();
      throw error instanceof AgentHostError ? error : new AgentHostError(code);
    }
  }

  /** One spawn and self-check; null asks for one more attempt (ENOENT re-probe, or a changed endpoint). */
  private async spawnOnce(attempt: number): Promise<Running | null> {
    const launch = this.opts.resolveLaunch();
    if ('failure' in launch) throw new AgentHostError(launch.failure);
    const loginPath = this.mode === 'work' ? await this.opts.loginPath : undefined;
    const endpoint = await this.opts.readEndpoint();
    if (endpoint === null) throw new AgentHostError('inference-stopped');
    const guardName = this.mode === 'work' ? workGuardName() : null;
    const home = this.mode === 'work' ? this.opts.agentHome : this.opts.paths.chatAgent;
    await rm(join(home, AGENT_MODELS_CACHE), { force: true }).catch(() => {});
    if (guardName === null) await this.prepareChatHome();
    else {
      await writeWorkGuard(this.opts.paths, workGuardManifest(guardName));
      this.syncWebGuard();
      await ensureWorkProcessDir(this.opts.paths);
      await removeStaleLedgers(this.opts.paths, (name) => this.knowsLedger(name), 'work');
      this.pdfToolOpen = await installPdfTool(this.opts.agentHome, this.opts.paths.workPdf).catch(() => false);
      const appPaths = await appReadPdfPaths(this.opts.agentHome).catch(() => []);
      this.appWorkflow = appPaths.length === 0 ? null : { name: READ_PDF_WORKFLOW, paths: appPaths };
    }
    const localLive = this.mode === 'work' ? await readLocalLiveWithTimeout(this.opts.readLocalLive) : null;
    const nodeMaxOldSpaceMb = this.mode === 'work' ? computeInitialNodeMaxOldSpaceMb(localLive) : undefined;
    const env =
      this.mode === 'work'
        ? workAgentEnv({
            base: this.opts.baseEnv ?? process.env,
            endpoint,
            agentHome: this.opts.agentHome,
            loginPath,
            claudeCode: this.opts.claudeCode?.() ?? true,
            maxAnswerTokens: this.opts.maxAnswerTokens(),
            autoCompactTokens: this.opts.autoCompactTokens?.(),
            nodeMaxOldSpaceMb,
          })
        : chatAgentEnv({
            paths: this.opts.paths,
            endpoint,
            username: this.opts.username ?? userInfo().username,
            maxAnswerTokens: this.opts.maxAnswerTokens(),
            autoCompactTokens: this.opts.autoCompactTokens?.(),
            ...(this.mode === 'personal' ? { maxRetries: PERSONAL_MODEL_TRIES } : {}),
          });
    if (launch.env !== undefined) Object.assign(env, launch.env);
    // Never `$HOME`: the agent reads its process cwd as a project (its `.mcp.json` and its `.claude`, `.agents` and
    // `.cursor` skills).
    const cwd = this.mode === 'work' ? this.opts.paths.workProcess : this.opts.paths.chatWorkspace;
    const fingerprint = endpointFingerprint(endpoint);
    let protocolError = false;
    let initialized = false;
    const proc = new AgentProcess(
      { command: launch.command, args: launch.args, env, cwd },
      {
        onNotification: (method, params) => this.onNotification(proc, method, params),
        onRequest: (method, params) => this.onRequest(proc, method, params),
        onProtocolError: (_reason: ProtocolErrorReason) => {
          protocolError = true;
          if (initialized) this.failure = chatFailure('agent-protocol-error');
        },
        onExit: (exit) => this.onExit(proc, exit),
      },
      this.opts.spawn ?? spawnAgent,
    );
    this.launchingProcess = proc;
    try {
      let facts;
      try {
        facts = readInitialize(
          await proc.client.request('initialize', initializeParams(this.opts.clientVersion), ACP_TIMEOUTS.initialize),
        );
      } catch (error) {
        const exit = await proc.kill(this.timings.stopTermMs);
        if (exit.errorCode === 'ENOENT' && attempt === 0) return null;
        if (protocolError || error instanceof AcpRpcError) throw new AgentHostError('agent-protocol-error');
        throw new AgentHostError(exit.errorCode === 'ENOENT' ? 'agent-missing' : 'agent-crashed');
      }
      const check = selfCheck(facts);
      if (!check.ok) {
        await proc.stop(this.timings.stopEofMs, this.timings.stopTermMs);
        if (check.row !== 5) throw new AgentHostError('agent-incompatible');
        const now = await this.opts.readEndpoint();
        if (now !== null && !sameEndpoint(endpointFingerprint(now), fingerprint) && attempt === 0) return null;
        throw new AgentHostError(endpoint.models.every(isDecisionModel) ? 'no-models' : 'inference-failed');
      }
      initialized = true;
      const running: Running = {
        process: proc,
        fingerprint,
        agentVersion: check.agentVersion,
        models: check.models,
        embeddedContext: check.embeddedContext,
        launch,
        guardHook: guardName === null ? null : workGuardHookName(guardName),
        browserGuardHook: guardName === null ? null : workBrowserGuardHookName(guardName),
        messagesOff: false,
        catalog: new Map(
          endpoint.models.map((m) => [m.name, { format: m.format, variant: m.variant, path: m.path }] as const),
        ),
        memoryGuard: null,
      };
      running.memoryGuard = this.createMemoryGuard(running);
      return running;
    } finally {
      if (this.launchingProcess === proc) this.launchingProcess = null;
    }
  }

  /** The home of Chat, or of Personal, whose paths are its own. */
  private async prepareChatHome(): Promise<void> {
    const paths = this.opts.paths;
    if (this.mode === 'personal') {
      await mkdir(paths.personal, { recursive: true, mode: 0o700 });
      await chmod(paths.personal, 0o700);
    }
    await ensureChatDirs(paths);
    await writeFileAtomic(paths.chatConfig, CHAT_CONFIG_TOML);
    await writeFileAtomic(paths.chatRequirements, CHAT_REQUIREMENTS_TOML);
    await removeChatSearchIndex(paths);
    await removeChatPromptHistory(paths);
    // Personal has a ledger folder of its own: every file there that no session has is an old one.
    await removeStaleLedgers(paths, (name) => this.knowsLedger(name), this.mode === 'chat' ? 'chat' : undefined);
  }

  /** A ledger or gate file name of a session the host knows. */
  private knowsLedger(name: string): boolean {
    for (const s of this.sessions.values()) {
      if (s.ledgerFile !== null && basename(s.ledgerFile) === name) return true;
      if (s.gateFile !== null && basename(s.gateFile) === name) return true;
    }
    return false;
  }

  private onExit(proc: AgentProcess, exit: AgentExit): void {
    const protocolError = exit.protocolError;
    for (const waiter of this.exitWaiters) waiter(exit);
    let exited: Running | null = null;
    if (this.running?.process === proc) {
      exited = this.running;
      this.running = null;
    } else if (this.retiring?.process === proc) {
      exited = this.retiring;
      this.retiring = null;
    } else return;
    exited.memoryGuard?.stop();
    for (const folder of this.folders.values()) {
      folder.busy.clear();
      folder.gen += 1;
    }
    const cold: string[] = [];
    const dropped: string[] = [];
    this.children.clear();
    const crashed = !exit.asked || protocolError;
    if (this.running === null) this.engineLost = false;
    for (const s of this.sessions.values()) {
      // Its `mlx_gmail`, `mlx_imessage`, `mlx_github`, `mlx_browser` and `mlx_logins` went with the agent.
      this.setGmailKey(s, null);
      this.setIMessageKey(s, null);
      this.setGithubKey(s, null);
      this.setBrowserKey(s, null);
      this.setLoginKey(s, null);
      this.setPersonalKey(s, null);
      this.endCompaction(s);
      this.endHookRun(s);
      if (s.recap !== null) this.endRecap(s, s.recap, 'failed');
      this.closeOwned(s, (o) => o.kind !== 'turn', 'cancelled');
      s.revisions.clear();
      if (s.wakeDue !== null || s.runWake !== null) dropped.push(s.id);
      s.wakeDue = null;
      s.runWake = null;
      clearRunStateTimers(s);
      if (s.tracker.tickedCount() > 0 || s.tracker.ownHelperCount() > 0 || s.tracker.taskCount() > 0)
        this.activityChanged(s);
      s.tracker.clear();
      this.agentsSettled(s);
      s.runNames.clear();
      s.runCalls.clear();
      s.scheduledRuns.clear();
      if (s.runs.size > 0 || s.endedRuns.size > 0) {
        clearStopTimers(s);
        s.runs.clear();
        s.endedRuns.clear();
        this.emitRuns(s);
      }
      if (s.wake !== null) {
        this.endWake(
          s,
          crashed
            ? { turnId: s.wake.turnId, outcome: 'agent-crashed', failure: chatFailure('agent-crashed') }
            : { turnId: s.wake.turnId, outcome: 'interrupted' },
        );
      }
      if (s.hot) cold.push(s.id);
      s.hot = false;
      s.browserImagesStale = false;
      s.switchingModel = 0;
      s.stoppingHelpers.clear();
      s.guarded = false;
      s.gateGrants = [];
      if (s.commands !== null) this.opts.listener?.onCommands?.(s.id, null);
      s.commands = null;
      s.commandsPull = null;
      s.goal = null;
    }
    this.syncWebGuard();
    this.readyServers.clear();
    this.mcpOpened.clear();
    this.clearIdle();
    if (exit.asked && !protocolError) {
      if (this.state !== 'blocked' && this.state !== 'failed') this.state = 'stopped';
    } else {
      const now = this.now();
      this.crashes = this.crashes.filter((t) => now - t < this.timings.crashWindowMs);
      this.crashes.push(now);
      if (this.crashes.length >= CRASHES_TO_FAIL) {
        this.state = 'failed';
        this.failure = chatFailure('agent-failed');
      } else {
        this.state = 'crashed';
        this.failure = chatFailure(protocolError ? 'agent-protocol-error' : 'agent-crashed');
      }
    }
    if (cold.length > 0) this.opts.listener?.onCold?.(cold);
    this.emitState();
    for (const id of dropped) this.opts.listener?.onWakeDropped?.(id);
  }

  /**
   * The stop ladder. The process leaves `running` at once, so no new call reaches it while it exits. `except`: the turn
   * that restarts it, which runs on in the next process.
   */
  private async stopProcess(except?: Caller): Promise<void> {
    const running = this.running;
    if (running === null) {
      this.retiring?.memoryGuard?.stop();
      if (this.retiring !== null) await this.retiring.process.exited;
      return;
    }
    running.memoryGuard?.stop();
    this.running = null;
    this.retiring = running;
    for (const s of this.sessions.values()) {
      if (s.turn !== null && s.turn !== except) s.turn.cancelled = true;
      if (s.wake !== null) s.wake.cancelled = true;
      this.closeInteractions(s, 'cancelled');
    }
    await running.process.stop(this.timings.stopEofMs, this.timings.stopTermMs);
  }

  private createMemoryGuard(running: Running): AgentMemoryGuard | null {
    if (this.mode !== 'work' || this.opts.memoryGuard === false) return null;
    const pid = running.process.pid;
    if (pid === undefined || !Number.isInteger(pid) || pid <= 1) return null;
    const options: AgentMemoryGuardOptions = {
      rootPid: pid,
      readLocalLive: this.opts.readLocalLive,
      onAgentLimitExceeded: () => {
        void this.killForMemoryLimit(running);
      },
    };
    return typeof this.opts.memoryGuard === 'function' ? this.opts.memoryGuard(options) : new AgentMemoryGuard(options);
  }

  /** Stops a Work agent process whose own memory leaked past its budget, detaching it before SIGTERM/SIGKILL. */
  private async killForMemoryLimit(running: Running): Promise<void> {
    if (this.running !== running || this.closed) return;
    running.memoryGuard?.stop();
    this.running = null;
    this.retiring = running;
    for (const s of this.sessions.values()) {
      if (s.turn !== null) s.turn.cancelled = true;
      if (s.wake !== null) s.wake.cancelled = true;
      this.closeInteractions(s, 'cancelled');
    }
    await running.process.kill(this.timings.stopTermMs);
  }

  private hasActiveHook(): boolean {
    for (const s of this.sessions.values()) {
      if (s.hookRun !== null) return true;
    }
    return false;
  }

  private isMemoryGuardActive(): boolean {
    return this.hasWork() || this.hasActiveHook();
  }

  private syncMemoryGuardActive(): void {
    this.running?.memoryGuard?.setActive(this.isMemoryGuardActive());
  }

  /** Stops the process of a launch in flight and waits until that launch settled. */
  private async abandonLaunch(): Promise<void> {
    this.generation += 1;
    const starting = this.starting;
    const proc = this.launchingProcess;
    if (proc !== null) await proc.stop(this.timings.stopEofMs, this.timings.stopTermMs);
    if (starting !== null) await starting.catch(() => {});
  }

  /**
   * A typed turn, a history op, a recap, a schedule's Delete or a create other than `except`, engine work, or (with
   * `tasks`) a command or monitor is live: the process must keep running.
   */
  private hasWork(except?: Caller, tasks = true): boolean {
    for (const create of this.creates) if (create !== except) return true;
    for (const s of this.sessions.values()) {
      if ((s.turn !== null && s.turn !== except) || engineWork(s) || (s.op !== null && s.op !== except)) return true;
      if (s.recap !== null && s.recap !== except) return true;
      if (s.switchingModel > 0) return true;
      for (const record of s.previews) if (record !== except) return true;
      for (const record of s.deleting.values()) if (record !== except) return true;
      if (tasks && processWork(s)) return true;
    }
    return false;
  }

  /**
   * What holds off the idle stop, helpers left out (the timer's guard asks about them): {@link hasWork}, a schedule, or
   * a run that waits on the person (only this process can resume it). Neither holds a stale process: the restart does
   * not wait for them, and the timer's guard must still ask.
   */
  private holdsIdle(): boolean {
    if (this.creates.size > 0) return true;
    for (const s of this.sessions.values()) {
      if (s.turn !== null || s.wake !== null || s.runs.size > 0 || s.op !== null || s.recap !== null) return true;
      if (s.switchingModel > 0 || s.previews.size > 0 || s.deleting.size > 0 || processWork(s)) return true;
      if (!this.stale && ((!this.staleSoon && s.tracker.scheduleCount() > 0) || runsWait(s))) return true;
    }
    return false;
  }

  private helpersLive(): boolean {
    for (const s of this.sessions.values()) if (s.tracker.helperCount() > 0) return true;
    return false;
  }

  /** The engine restarted under live commands or monitors: only the user's message may restart the agent now. */
  private lostTasks(): boolean {
    if (!this.engineLost) return false;
    for (const s of this.sessions.values()) if (processWork(s)) return true;
    return false;
  }

  /** After a turn, a wake, a run, a helper, a command or a schedule ended: the stale restart, else the idle timer. */
  private idleStep(): void {
    this.syncMemoryGuardActive();
    if (this.stale || this.isSoftStale()) this.restartIfIdle();
    else this.scheduleIdle();
  }

  private restartIfIdle(): void {
    const hard = this.stale;
    const soft = !hard && this.isSoftStale();
    if ((!hard && !soft) || this.running === null) return;
    if (this.hasWork()) {
      // Only helpers hold it: the idle timer's guard drops the ones the agent no longer runs.
      this.scheduleIdle();
      return;
    }
    if (soft && this.softRestartWaits()) {
      this.scheduleIdle();
      return;
    }
    if (this.wakeComes()) this.scheduleIdle();
    else void this.stopIdle();
  }

  private isSoftStale(): boolean {
    if (this.staleSoon) return true;
    for (const s of this.sessions.values()) if (s.hot && s.browser && s.browserImagesStale) return true;
    return false;
  }

  /** A config change does not wait for a schedule: the agent loads it again with its conversation. */
  private softRestartWaits(): boolean {
    return this.runWaits() || (!this.staleSoon && this.hasSchedules());
  }

  private hasSchedules(): boolean {
    for (const s of this.sessions.values()) if (s.tracker.scheduleCount() > 0) return true;
    return false;
  }

  /** A command, a monitor, a helper or a run ended, and the turn the agent starts for it has not started yet. */
  private wakeComes(): boolean {
    for (const s of this.sessions.values()) if (s.wakeDue !== null || s.runWake !== null) return true;
    return false;
  }

  private runWaits(): boolean {
    for (const s of this.sessions.values()) if (runsWait(s)) return true;
    return false;
  }

  /** Stops an idle process; a stale host is fresh once it is gone. */
  private async stopIdle(): Promise<void> {
    await this.stopProcess();
    if (this.stale && this.running === null && this.starting === null && !this.closed) {
      this.stale = false;
      this.emitState();
    }
  }

  private clearIdle(): void {
    if (this.idleTimer !== null) clearTimeout(this.idleTimer);
    this.idleTimer = null;
  }

  private scheduleIdle(): void {
    this.clearIdle();
    if (this.running === null || this.holdsIdle() || this.closed) return;
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null;
      void this.idleFired();
    }, this.timings.idleStopMs);
    this.idleTimer.unref?.();
  }

  /**
   * The idle timer: stops the process when nothing holds it. When only helpers do, `_x.ai/subagent/list_running`
   * (soft) drops the ones the agent no longer runs, whose end line was lost; a helper it still lists, one that started
   * after the request went, or a missed reply, keeps the process until the next timer.
   */
  private async idleFired(): Promise<void> {
    const running = this.running;
    if (running === null || this.closed || this.holdsIdle()) return;
    if (this.helpersLive()) {
      for (const s of this.sessions.values()) {
        if (s.tracker.helperCount() === 0) continue;
        const asked = s.tracker.helperMark();
        let listed: Set<string> | null;
        try {
          listed = readRunningSubagents(
            await running.process.client.requestSoft(
              '_x.ai/subagent/list_running',
              { sessionId: s.id },
              this.timings.listRunningMs,
            ),
          );
        } catch {
          listed = null;
        }
        if (this.running !== running || this.closed) return;
        const ticked = s.tracker.tickedCount();
        const agents = s.tracker.agentsVersion();
        if (listed !== null && this.sessions.get(s.id) === s && s.tracker.keepListed(listed, asked, runsHeld(s))) {
          this.agentsSettled(s);
          if (s.tracker.tickedCount() !== ticked || s.tracker.agentsVersion() !== agents) this.activityChanged(s);
          this.opts.listener?.onWork?.(s.id);
          this.emitState();
        }
      }
      if (this.holdsIdle() || this.helpersLive()) {
        this.idleStep();
        return;
      }
    }
    void this.stopIdle();
  }

  // ── sessions ───────────────────────────────────────────────────────────────────────────────────────────────────

  private register(
    id: string,
    cwd: string,
    modelId: string,
    hot = true,
    ledgerFile: string | null = this.newLedgerFile(),
    gateFile: string | null = this.gateFileFor(ledgerFile),
  ): HostSession {
    const session: HostSession = {
      id,
      cwd,
      modelId,
      run: null,
      personalKey: null,
      guarded: false,
      hot,
      creating: false,
      loading: null,
      loadCall: null,
      loadHard: false,
      ledger: new AddressLedger(),
      ledgerEpoch: 0,
      ledgerFile,
      ledgerDirty: false,
      links: new PageLinks(),
      hasRead: false,
      gateFile,
      gateGrants: [],
      web: NO_WEB,
      gmail: false,
      gmailAccounts: [],
      gmailKey: null,
      imessage: false,
      imessageKey: null,
      github: false,
      githubKey: null,
      logins: false,
      loginKey: null,
      peerLed: false,
      loginStops: [],
      mailRead: false,
      imessageRead: false,
      isolatedExternal: false,
      browser: false,
      browserImages: false,
      browserImagesStale: false,
      browserKey: null,
      browserOwners: new Map(),
      helperOwners: new Map(),
      stoppingHelpers: new Map(),
      switchingModel: 0,
      previews: new Set(),
      turn: null,
      interactions: new Map(),
      printed: new Set(),
      runs: new Map(),
      endedRuns: new Map(),
      runNames: new Map(),
      runCalls: new Map(),
      revisions: new Map(),
      wake: null,
      wakeDue: null,
      runWake: null,
      scheduledRuns: new Map(),
      runStateTimers: new Map(),
      tracker: new ActivityTracker(),
      activityTimer: null,
      bg: { approvals: 0, approvalEpoch: 0 },
      editsGranted: false,
      granted: false,
      compaction: null,
      hookRun: null,
      op: null,
      commands: null,
      commandsPull: null,
      recap: null,
      deleting: new Map(),
      goal: null,
      efforts: null,
      effort: null,
      perfMetrics: false,
      models: null,
      noted: null,
    };
    this.sessions.set(id, session);
    return session;
  }

  private drop(sessionId: string): void {
    const session = this.sessions.get(sessionId);
    if (session !== undefined) {
      session.gateGrants = [];
      this.closeInteractions(session, 'cancelled');
      if (session.activityTimer !== null) clearTimeout(session.activityTimer);
      if (session.recap?.timer != null) clearTimeout(session.recap.timer);
      clearStopTimers(session);
      clearRunStateTimers(session);
      this.setGmailKey(session, null);
      this.setIMessageKey(session, null);
      this.setGithubKey(session, null);
      this.setBrowserKey(session, null);
      session.helperOwners.clear();
      session.stoppingHelpers.clear();
      this.setLoginKey(session, null);
      this.setPersonalKey(session, null);
    }
    for (const [child, parent] of this.children) if (parent === session) this.children.delete(child);
    this.watches?.dropSession(sessionId);
    this.sessions.delete(sessionId);
    this.readyServers.delete(sessionId);
    this.mcpOpened.delete(sessionId);
    this.readyWaiters.delete(sessionId);
    if (session !== undefined) {
      removeLedgerFile(session.ledgerFile);
      removeLedgerFile(session.gateFile);
    }
    this.syncWebGuardFlag();
  }

  /** A new ledger file path; the file is written before the session's `mlx_web` can start. */
  private newLedgerFile(): string | null {
    return join(this.opts.paths.webLedger, `${this.mode}-${randomUUID()}.json`);
  }

  /** Work: the per-session gate file sharing the ledger's `work-<uuid>` stem so stale sweeps match both. */
  private gateFileFor(ledgerFile: string | null): string | null {
    if (this.mode !== 'work' || ledgerFile === null) return null;
    return ledgerFile.endsWith('.json') ? `${ledgerFile.slice(0, -5)}.gate` : `${ledgerFile}.gate`;
  }

  /**
   * Writes the session's ledger file. Synchronous: the agent sends a call's result before the next call's permission
   * request, and both are read in order, so the file holds a page's links before a call that follows one can run. A
   * failed write leaves the older file (or none), which allows fewer addresses, never more.
   */
  private saveLedger(session: HostSession): void {
    session.ledgerDirty = !saveLedgerFile(session.ledgerFile, session.ledger.members());
  }

  /**
   * The ledger entries of kept `mlx_web` and `mlx_browser` results. A browser result, only one the app's `mlx_browser`
   * gave ({@link isBrowserResult}), goes through the same reader as the live call ({@link ledgerAdds}); one whose output
   * was cut is skipped, as a cut address would be one the live call never added. A cut input alone does not skip it.
   */
  private seedResults(session: HostSession, entries: readonly TranscriptEntry[]): void {
    for (const entry of entries) {
      if (entry.kind !== 'tool' || entry.output === undefined) continue;
      if (isWebToolName(entry.name)) {
        const result = parseWebResultText(entry.output);
        if (result !== null) {
          if (result.kind !== 'error') session.hasRead = true;
          if (this.mode === 'personal') session.links.learn(result, session.ledger, null);
          applyWebResult(result, { ledger: session.ledger });
        }
      }
      if (isBrowserResult(entry) && !toolOutputCut(entry)) {
        for (const add of ledgerAdds(entry.output)) learnBrowser(session.ledger, add);
      }
    }
  }

  private seedLedger(session: HostSession, entries: readonly TranscriptEntry[] | undefined): void {
    if (entries === undefined) return;
    if (entriesReadMail(entries)) this.markMailRead(session);
    if (entriesReadIMessage(entries)) this.markIMessageRead(session);
    if (this.mode === 'personal') {
      // The transcript does not say which part of a message was pasted.
      for (const words of this.personal?.typed(session.id) ?? []) session.ledger.addUserText(words);
      this.seedResults(session, entries);
      this.saveLedger(session);
      return;
    }
    for (const entry of entries) {
      // The live ledger reads no note: an act deny note names the tab's site, and an agent build that does not mark
      // typed prompts keeps it as a bare user message.
      if (entry.kind === 'user' && entry.note !== true && !isBrowserActDeniedNote(entry.text)) {
        session.ledger.addUserText(entry.text);
      }
    }
    this.seedResults(session, entries);
    this.saveLedger(session);
  }

  /**
   * Work: restores `mailRead` and the address-ledger entries of `mlx_web` and `mlx_browser` results on reload from
   * retained subagent `updates.jsonl` files (bounded BFS over child transcripts, max {@link SUBAGENT_MAIL_SCAN_MAX}
   * children and depth {@link SUBAGENT_MAIL_SCAN_DEPTH}).
   */
  private async seedSubagentHistory(
    session: HostSession,
    entries: readonly TranscriptEntry[] | undefined,
  ): Promise<void> {
    if (this.mode !== 'work' || entries === undefined || this.opts.sessionDir === undefined) return;
    const before = session.ledger.size;
    const epoch = session.ledgerEpoch;
    const seen = new Set<string>();
    const queue: Array<{ childId: string; depth: number }> = [];
    const enqueue = (list: readonly TranscriptEntry[], depth: number): void => {
      for (const childId of childIdsOf(list)) {
        if (seen.has(childId) || seen.size >= SUBAGENT_MAIL_SCAN_MAX) continue;
        seen.add(childId);
        queue.push({ childId, depth });
      }
    };
    enqueue(entries, 1);
    for (let i = 0; i < queue.length; i += 1) {
      if (this.sessions.get(session.id) !== session || session.ledgerEpoch !== epoch) return;
      const { childId, depth } = queue[i]!;
      const text = await readAgentUpdates(this.opts.sessionDir(childId));
      if (this.sessions.get(session.id) !== session || session.ledgerEpoch !== epoch) return;
      if (text === '') continue;
      const childEntries = parseUpdates(text, { helper: true, sessionId: childId }).transcript;
      if (!session.mailRead && entriesReadMail(childEntries)) this.markMailRead(session);
      if (!session.imessageRead && entriesReadIMessage(childEntries)) this.markIMessageRead(session);
      this.seedResults(session, childEntries);
      if (depth < SUBAGENT_MAIL_SCAN_DEPTH) enqueue(childEntries, depth + 1);
    }
    if (session.ledger.size !== before || session.ledgerDirty) this.saveLedger(session);
  }

  /** Synchronous sibling of {@link seedSubagentHistory} for {@link rebuildLedger} after a rewind. */
  private seedSubagentHistorySync(session: HostSession, entries: readonly TranscriptEntry[] | undefined): void {
    if (this.mode !== 'work' || entries === undefined || this.opts.sessionDir === undefined) return;
    const before = session.ledger.size;
    const seen = new Set<string>();
    const queue: Array<{ childId: string; depth: number }> = [];
    const enqueue = (list: readonly TranscriptEntry[], depth: number): void => {
      for (const childId of childIdsOf(list)) {
        if (seen.has(childId) || seen.size >= SUBAGENT_MAIL_SCAN_MAX) continue;
        seen.add(childId);
        queue.push({ childId, depth });
      }
    };
    enqueue(entries, 1);
    for (let i = 0; i < queue.length; i += 1) {
      const { childId, depth } = queue[i]!;
      const text = readAgentUpdatesSync(this.opts.sessionDir(childId));
      if (text === '') continue;
      const childEntries = parseUpdates(text, { helper: true, sessionId: childId }).transcript;
      if (!session.mailRead && entriesReadMail(childEntries)) this.markMailRead(session);
      if (!session.imessageRead && entriesReadIMessage(childEntries)) this.markIMessageRead(session);
      this.seedResults(session, childEntries);
      if (depth < SUBAGENT_MAIL_SCAN_DEPTH) enqueue(childEntries, depth + 1);
    }
    if (session.ledger.size !== before || session.ledgerDirty) this.saveLedger(session);
  }

  private async sessionCwd(requested: string | undefined): Promise<string> {
    if (this.mode !== 'work') return realpath(this.opts.paths.chatWorkspace);
    if (requested === undefined || requested === '') throw new AgentHostError('cwd-invalid');
    const check = this.opts.checkCwd;
    if (check !== undefined) {
      const folder = await check(requested).catch(() => null);
      if (folder === null || !folder.ok) throw new AgentHostError('cwd-invalid');
      return folder.path;
    }
    try {
      return await realpath(requested);
    } catch {
      throw new AgentHostError('cwd-invalid');
    }
  }

  /** A run that does not read the web gets no web tools, whatever is set up. */
  private sessionWeb(run: RunStart | null = null): ChatWebEnv {
    return run !== null && run.reads !== 'web' ? NO_WEB : this.opts.providers.chatWeb();
  }

  /** Personal: whether a session that starts or loads now may read the account. A run reads only what its job says. */
  private mayRead(source: AccountSource, run: RunStart | null): boolean {
    if (this.mode !== 'personal') return true;
    return run === null ? this.personal?.sources()[source] === true : run.reads === source;
  }

  /**
   * Personal: `mlx_personal` for a session that starts or loads now, with a new key, and the session's system prompt.
   * Without its tools a session of Personal is of no use, so it does not start.
   */
  private sessionPersonal(run: RunStart | null, web: ChatWebEnv, accounts: SessionAccounts): PersonalParts | null {
    if (this.mode !== 'personal') return null;
    const source = this.personal;
    const { personalServer: server, chatSkills } = this.opts;
    if (source === undefined || server === undefined || !source.serves() || source.endpoint === '') {
      throw new AgentHostError('agent-crashed');
    }
    const onWeb = this.opts.webServer !== undefined && workWebEnabled(web);
    if (run === null && onWeb && chatSkills === undefined) throw new AgentHostError('skill-bundle-corrupt');
    const rules = onWeb && chatSkills !== undefined ? skillBody(chatSkills.web).trimEnd() : null;
    const system = run?.system ?? source.threadSystem({ web: rules, sources: accounts });
    const key = run === null ? source.issueKey('thread') : source.issueKey('run', run.runId);
    if (key === null) throw new AgentHostError('agent-crashed');
    const kind = run === null ? 'thread' : 'run';
    return { server: { ...server, kind, endpoint: source.endpoint, key }, system, run };
  }

  /** The session's `mlx_personal` key now, bound to the session's id; the one it had is revoked. */
  private setPersonalKey(session: HostSession, key: string | null): void {
    if (session.personalKey !== key) this.personal?.revokeKey(session.personalKey);
    session.personalKey = key;
    if (key !== null) this.personal?.bindKey(key, session.id);
  }

  /** `mlx_gmail` for a session that starts or loads now, with a new key, or null while Gmail is off for this mode. */
  private sessionGmail(run: RunStart | null = null): GmailServerInput | null {
    const gmail = this.opts.gmail;
    const server = this.opts.gmailServer;
    if (!this.mayRead('mail', run)) return null;
    if (gmail === undefined || server === undefined || !gmail.serves(this.mode) || gmail.endpoint === '') return null;
    const accounts = gmail.accounts(this.mode);
    const key = gmail.issueKey(this.mode, run === null ? 'session' : 'run');
    if (key === null || accounts.length === 0) {
      gmail.revokeKey(key);
      return null;
    }
    return { ...server, endpoint: gmail.endpoint, key, extraCaCerts: this.opts.extraCaCerts, accounts };
  }

  /** The session's `mlx_gmail` key now; the one it had is revoked. */
  private setGmailKey(session: HostSession, key: string | null): void {
    if (session.gmailKey !== key) this.opts.gmail?.revokeKey(session.gmailKey);
    session.gmailKey = key;
  }

  /** `mlx_imessage` for a session that starts or loads now, with a new key, or null while iMessage is off for this mode. */
  private sessionIMessage(run: RunStart | null = null): IMessageServerInput | null {
    const imessage = this.opts.imessage;
    const server = this.opts.imessageServer;
    if (!this.mayRead('messages', run)) return null;
    if (imessage === undefined || server === undefined || !imessage.serves(this.mode) || imessage.endpoint === '') {
      return null;
    }
    const key = imessage.issueKey(this.mode, run === null ? 'session' : 'run');
    if (key === null) return null;
    return { ...server, endpoint: imessage.endpoint, key };
  }

  /** The session's `mlx_imessage` key now; the one it had is revoked. */
  private setIMessageKey(session: HostSession, key: string | null): void {
    if (session.imessageKey !== key) this.opts.imessage?.revokeKey(session.imessageKey);
    session.imessageKey = key;
  }

  /** `mlx_github` for a session of Personal that starts or loads now, with a new key, or null while GitHub is off. */
  private sessionGithub(run: RunStart | null = null): GithubServerInput | null {
    const github = this.opts.github;
    const server = this.opts.githubServer;
    if (this.mode !== 'personal' || !this.mayRead('github', run)) return null;
    if (github === undefined || server === undefined || !github.serves('personal') || github.endpoint === '') {
      return null;
    }
    const key = github.issueKey('personal', run === null ? 'session' : 'run');
    return key === null ? null : { ...server, endpoint: github.endpoint, key };
  }

  /** The session's `mlx_github` key now; the one it had is revoked. */
  private setGithubKey(session: HostSession, key: string | null): void {
    if (session.githubKey !== key) this.opts.github?.revokeKey(session.githubKey);
    session.githubKey = key;
  }

  /** Whether the model takes images now; false when unknown. */
  private async modelImages(modelId: string): Promise<boolean> {
    if (this.opts.modelImages === undefined) return false;
    try {
      return await this.opts.modelImages(modelId);
    } catch {
      return false;
    }
  }

  /**
   * After a hot model switch: if `mlx_browser` was spawned with the other vision capability (`MLX_BROWSER_IMAGES`),
   * mark this session soft-stale so the process restarts once idle with no paused workflows or active schedules.
   */
  private async syncBrowserImages(running: Running, session: HostSession, modelId: string): Promise<void> {
    if (!session.browser || this.opts.browser === undefined) return;
    const nextImages = await this.modelImages(modelId);
    if (
      this.running !== running ||
      this.sessions.get(session.id) !== session ||
      !session.browser ||
      session.modelId !== modelId
    ) {
      return;
    }
    session.browserImagesStale = nextImages !== session.browserImages;
    if (session.browserImagesStale) this.idleStep();
  }

  /** `mlx_browser` for a session that starts or loads now, with a new key, or null with no browser or endpoint. */
  private sessionBrowser(images: boolean): BrowserServerInput | null {
    const browser = this.opts.browser;
    const server = this.opts.browserServer;
    if (this.mode === 'personal') return null;
    if (browser === undefined || server === undefined || browser.endpoint === '') return null;
    const key = browser.issueKey(this.mode);
    return key === null ? null : { ...server, endpoint: browser.endpoint, key, images };
  }

  /** The session's `mlx_browser` key now; the one it had is revoked, and with it its owners' answers. */
  private setBrowserKey(session: HostSession, key: string | null): void {
    if (session.browserKey !== key) {
      this.opts.browser?.revokeKey(session.browserKey);
      session.browserOwners.clear();
      session.helperOwners.clear();
    }
    session.browserKey = key;
  }

  /** The owner ended: its browser calls stop, its grants and answers go. */
  private endBrowserOwner(session: HostSession, owner: string): void {
    session.browserOwners.delete(owner);
    this.opts.browser?.ownerEnded(session.browserKey, owner);
  }

  /** `mlx_logins` for a session that starts or loads now, with a new key, or null while the switch is off. */
  private sessionLogins(): LoginsServerInput | null {
    const logins = this.opts.logins;
    const server = this.opts.loginsServer;
    if (this.mode === 'personal') return null;
    if (logins === undefined || server === undefined || !logins.serves() || logins.endpoint === '') return null;
    const key = logins.issueKey(this.mode);
    return key === null ? null : { ...server, endpoint: logins.endpoint, key };
  }

  /** The session's `mlx_logins` key now, bound to the session's id; the one it had is revoked. */
  private setLoginKey(session: HostSession, key: string | null): void {
    if (session.loginKey !== key) this.opts.logins?.revokeKey(session.loginKey);
    session.loginKey = key;
    if (key !== null) this.opts.logins?.bindKey(key, session.id);
  }

  private newParams(
    running: Running,
    cwd: string,
    modelId: string,
    web: ChatWebEnv,
    ledgerFile: string | null,
    gateFile: string | null,
    gmail: GmailServerInput | null,
    imessage: IMessageServerInput | null,
    github: GithubServerInput | null,
    browser: BrowserServerInput | null,
    logins: LoginsServerInput | null,
    images: boolean,
    personal: PersonalParts | null,
  ): Record<string, unknown> {
    if (this.mode === 'personal') {
      if (personal === null) throw new AgentHostError('agent-crashed');
      const server = this.opts.webServer;
      return personalSessionParams({
        cwd,
        modelId,
        system: personal.system,
        personal: personal.server,
        web:
          server !== undefined && ledgerFile !== null && workWebEnabled(web)
            ? { server, config: web, ledgerFile, extraCaCerts: this.opts.extraCaCerts }
            : null,
        gmail,
        imessage,
        github,
        run: personal.run,
      });
    }
    this.machine ??= this.opts.machine ?? machineFacts();
    const about = aboutSession({
      appVersion: this.opts.clientVersion,
      mode: this.mode,
      machine: this.machine,
      modelId,
      model: running.catalog.get(modelId) ?? null,
      contextTokens: running.models.find((m) => m.modelId === modelId)?.contextTokens ?? null,
      home: this.opts.homeDir ?? homedir(),
    });
    if (this.mode === 'work') {
      const browserBundle = join(this.opts.paths.plugins, BROWSER_SKILL_BUNDLE);
      const rawPluginDirs = this.opts.providers.workPluginDirs({ browser: browser !== null });
      const pluginDirs = browser === null ? rawPluginDirs.filter((dir) => dir !== browserBundle) : rawPluginDirs;
      const help = join(this.opts.paths.plugins, HELP_SKILL_BUNDLE);
      const server = this.opts.webServer;
      return workSessionParams({
        cwd,
        modelId,
        images,
        guardDir: this.opts.paths.workGuard,
        pluginDirs,
        about,
        helpSkill: pluginDirs.includes(help) ? join(help, ...HELP_SKILL_FILE.split('/')) : null,
        web:
          server !== undefined && ledgerFile !== null && workWebEnabled(web)
            ? { server, config: web, ledgerFile, gateFile, extraCaCerts: this.opts.extraCaCerts }
            : null,
        gmail,
        imessage,
        browser,
        browserSkill:
          browser !== null && pluginDirs.includes(browserBundle)
            ? join(browserBundle, ...BROWSER_SKILL_FILE.split('/'))
            : null,
        logins,
      });
    }
    if (this.opts.chatSkills === undefined || this.opts.webServer === undefined || ledgerFile === null) {
      throw new AgentHostError('skill-bundle-corrupt');
    }
    return chatSessionParams({
      cwd,
      modelId,
      webServer: this.opts.webServer,
      web,
      extraCaCerts: this.opts.extraCaCerts,
      skills: this.opts.chatSkills,
      about,
      pluginDir: pluginDir(this.opts.paths, CHAT_SKILL_PLUGIN),
      ledgerFile,
      gmail,
      imessage,
      browser,
      logins,
    });
  }

  /**
   * Rows 1–7 of the guard. A failure drops the session from the table. Only a session `session/new` just made is also
   * removed through the agent (best effort): a loaded one is the user's saved conversation, and a reopen can fail for
   * reasons that say nothing about it (a slow `mlx_web` start, a changed binary).
   */
  private async guard(
    running: Running,
    session: HostSession,
    reply: ReturnType<typeof readSessionReply>,
    modelId: string,
    fresh: boolean,
    soft = false,
  ): Promise<GuardResult> {
    const servers = sessionServers(session, this.mode, this.opts.webServer !== undefined);
    let mcpReady = false;
    mcpReady = await this.waitReady(session.id, servers);
    let info: SessionInfoFacts | null = null;
    try {
      const params = { sessionId: session.id };
      const ms = ACP_TIMEOUTS['_x.ai/session/info'];
      info = readSessionInfo(
        soft && !session.loadHard
          ? await this.softLoadCall(running, '_x.ai/session/info', params, ms)
          : await this.call(running, '_x.ai/session/info', params, ms),
      );
    } catch (error) {
      if (!(error instanceof AcpRpcError)) {
        this.drop(session.id);
        throw error;
      }
    }
    const result = checkSession({
      profile: profileOf(this.mode, session),
      reply,
      info,
      mcpReady,
      mcpServers: servers.length,
      requestedModelId: modelId,
      cwd: session.cwd,
    });
    if (result.ok) {
      this.mismatches = 0;
      session.guarded = true;
      session.hot = true;
      return result;
    }
    // This says nothing of the agent, and three of them would end Personal.
    const isAccountServer = result.row === 4 && this.hadAccounts(session) && this.waitsForAccount(session.id, servers);
    this.drop(session.id);
    if (fresh && this.running === running) {
      running.process.client
        .request(
          '_x.ai/session/delete',
          { sessionId: session.id, cwd: session.cwd },
          ACP_TIMEOUTS['_x.ai/session/delete'],
        )
        .catch(() => {});
    }
    if (result.reason === 'profile-mismatch' && !isAccountServer) {
      this.mismatches += 1;
      if (this.mismatches >= MISMATCHES_TO_BLOCK) {
        this.failure = chatFailure('agent-incompatible');
        this.state = 'blocked';
        this.emitState();
        void this.stopProcess();
      }
    }
    return result;
  }

  /** Of `names` only servers of the user's accounts did not start. */
  private waitsForAccount(sessionId: string, names: readonly string[]): boolean {
    const ready = this.readyServers.get(sessionId);
    const missing = names.filter((name) => ready?.has(name) !== true);
    return missing.length > 0 && missing.every((name) => ACCOUNT_SERVERS.includes(name));
  }

  private waitReady(sessionId: string, names: readonly string[]): Promise<boolean> {
    const ready = (): boolean => names.every((name) => this.readyServers.get(sessionId)?.has(name) === true);
    if (ready()) return Promise.resolve(true);
    return new Promise((resolve) => {
      let finished = false;
      const finish = (value: boolean): void => {
        if (finished) return;
        finished = true;
        clearTimeout(timer);
        this.exitWaiters.delete(onExit);
        resolve(value);
      };
      const timer = setTimeout(() => finish(false), this.timings.mcpReadyMs);
      const onExit = (): void => finish(false);
      this.exitWaiters.add(onExit);
      const waiters = this.readyWaiters.get(sessionId) ?? [];
      waiters.push(() => {
        if (!ready()) return false;
        finish(true);
        return true;
      });
      this.readyWaiters.set(sessionId, waiters);
    });
  }

  /**
   * `session/load` and the guard. Hard (a turn's): each call's {@link ACP_TIMEOUTS} miss stops the agent. Soft: the load
   * has no deadline of its own (its waiter's {@link softWait} ends the op) and the guard's read is soft, until a turn
   * waits on it (`loadHard`): from then on each call is a turn's.
   */
  private async load(running: Running, session: HostSession, load: LoadInput, soft: boolean): Promise<GuardResult> {
    // A run ends with its agent process: loaded again its session would be one of the thread.
    if (session.run !== null) throw new AgentHostError('agent-crashed');
    const cwd = await this.sessionCwd(this.mode === 'work' ? load.cwd : undefined);
    session.cwd = cwd;
    session.modelId = load.modelId;
    if (!listsModel(running, load.modelId)) throw new AgentHostError('model-unavailable');
    const web = this.sessionWeb();
    session.web = web;
    this.seedLedger(session, load.entries);
    await this.seedSubagentHistory(session, load.entries);
    const isolatedExternal =
      session.isolatedExternal || load.isolatedExternal === true || this.opts.isIsolatedExternal?.(session.id) === true;
    session.isolatedExternal = isolatedExternal;
    const images = await this.modelImages(load.modelId);
    const gmail = isolatedExternal ? null : this.sessionGmail();
    session.gmail = gmail !== null;
    session.gmailAccounts = gmail?.accounts ?? [];
    this.setGmailKey(session, gmail?.key ?? null);
    const imessage = isolatedExternal ? null : this.sessionIMessage();
    session.imessage = imessage !== null;
    this.setIMessageKey(session, imessage?.key ?? null);
    const github = this.sessionGithub();
    session.github = github !== null;
    this.setGithubKey(session, github?.key ?? null);
    const browser = isolatedExternal ? null : this.sessionBrowser(images);
    session.browser = browser !== null;
    session.browserImages = browser !== null && images;
    session.browserImagesStale = false;
    this.setBrowserKey(session, browser?.key ?? null);
    const logins = isolatedExternal ? null : this.sessionLogins();
    session.logins = logins !== null;
    this.setLoginKey(session, logins?.key ?? null);
    const personal = this.sessionPersonal(null, web, accountsOf(session));
    this.setPersonalKey(session, personal?.server.key ?? null);
    this.saveLedger(session);
    session.gateGrants = [];
    this.writeGate(session);
    this.syncWebGuardFlag();
    const params = loadSessionParams(
      this.newParams(
        running,
        cwd,
        load.modelId,
        web,
        session.ledgerFile,
        session.gateFile,
        gmail,
        imessage,
        github,
        browser,
        logins,
        images,
        personal,
      ),
      session.id,
    );
    let answer: unknown;
    if (soft) {
      const call = running.process.client.start('session/load', params, null);
      if (session.loadHard) running.process.client.harden(call.id, ACP_TIMEOUTS['session/load']);
      session.loadCall = { client: running.process.client, id: call.id };
      try {
        answer = await this.replyOf(running, call.reply);
      } finally {
        if (session.loadCall?.id === call.id) session.loadCall = null;
      }
    } else {
      answer = await this.call(running, 'session/load', params, ACP_TIMEOUTS['session/load']);
    }
    let reply = readSessionReply(answer);
    session.efforts = reply.efforts;
    session.effort = reply.effort;
    if (reply.currentModelId !== load.modelId) {
      const switched = await this.switchModel(running, session, load.modelId).catch((error: unknown) => {
        this.drop(session.id);
        throw error;
      });
      if (switched === 'slow') {
        this.drop(session.id);
        throw new AgentHostError('agent-slow');
      }
      reply = { ...reply, currentModelId: switched === 'ok' ? load.modelId : null };
    }
    const guard = await this.guard(running, session, { ...reply, sessionId: session.id }, load.modelId, false, soft);
    if (guard.ok && this.mode === 'work') {
      session.editsGranted = false;
      this.pullCommands(running, session);
      this.opts.listener?.onSessionReady?.(session.id);
    }
    return guard;
  }

  /**
   * `session/set_model`, then `_x.ai/session/info` to confirm it, both soft: a switch to another model family compacts
   * the conversation before it answers, and a missed hard deadline would stop the agent with every session in it.
   * `slow`: the agent did not confirm the model in {@link HostTimings.modelSwitchMs}; `refused`: it answered with
   * another model or an error.
   */
  private async switchModel(
    running: Running,
    session: HostSession,
    modelId: string,
  ): Promise<'ok' | 'refused' | 'slow'> {
    const soft = async (method: string, params: unknown, ms: number): Promise<unknown> => {
      try {
        return await running.process.client.requestSoft(method, params, ms);
      } catch (error) {
        if (!(error instanceof AcpSoftTimeoutError)) return this.replyOf(running, Promise.reject(error));
        error.late.catch(() => {});
        return MISSED;
      }
    };
    session.efforts = null;
    session.effort = null;
    let late: boolean;
    let info: unknown;
    try {
      late =
        (await soft('session/set_model', { sessionId: session.id, modelId }, this.timings.modelSwitchMs)) === MISSED;
    } catch (error) {
      if (error instanceof AcpRpcError) return 'refused';
      throw error;
    }
    try {
      info = await soft('_x.ai/session/info', { sessionId: session.id }, this.timings.contextInfoMs);
    } catch (error) {
      if (error instanceof AcpRpcError) return late ? 'slow' : 'refused';
      throw error;
    }
    if (info !== MISSED && readSessionInfo(info)?.model === modelId) {
      session.modelId = modelId;
      return 'ok';
    }
    return late || info === MISSED ? 'slow' : 'refused';
  }

  private loadOnce(running: Running, session: HostSession, load: LoadInput, soft: boolean): Promise<GuardResult> {
    if (session.loading === null) {
      const loading = this.load(running, session, load, soft).finally(() => {
        if (session.loading !== loading) return;
        session.loading = null;
        session.loadHard = false;
      });
      session.loading = loading;
    }
    return session.loading;
  }

  /**
   * The head of a turn, of every history op but a fork, of a recap and of a schedule's Delete: start the agent (a stale one is restarted when
   * nothing but `caller` runs), then load the session and pass its guard when this process has not. Null when `gone`
   * turned true between the steps. A turn's load is hard, as it always was. Any other caller's is soft: past
   * {@link HostTimings.loadSoftMs} it throws `load-slow` and the agent, with every command and run it holds, lives on;
   * the load goes on and its late reply loads the session, and nothing of the caller runs after it.
   */
  private async ensureLoaded(
    session: HostSession,
    load: LoadInput,
    caller: Caller,
    gone: () => boolean,
  ): Promise<Loaded | null> {
    const turn = 'turnId' in caller;
    const running = await this.ensureRunning(caller, turn, load.modelId);
    if (gone()) return null;
    if (session.guarded && this.sessions.has(session.id)) return { running };
    if (!this.sessions.has(session.id)) this.sessions.set(session.id, session);
    // The agent fires an overdue schedule as the session loads: a load a peer waits for makes that wake the peer's.
    if (load.unlinkedOnly === true) this.peerTakes(session);
    const loading = this.loadOnce(running, session, load, !turn);
    if (turn) {
      session.loadHard = true;
      session.loadCall?.client.harden(session.loadCall.id, ACP_TIMEOUTS['session/load']);
    }
    let guard: GuardResult;
    try {
      guard = turn ? await loading : await this.softWait(loading);
    } catch (error) {
      if (this.hadAccounts(session) && isServerFault(error)) this.leaveAccountsOut();
      throw error;
    }
    if (gone()) return null;
    if (guard.ok) return { running };
    const isServer = guard.reason === 'profile-mismatch' && this.hadAccounts(session);
    if (!isServer || !this.leaveAccountsOut()) return { refused: guard.reason };
    // The process keeps the prompt that a session was first loaded with, so the next try needs a new one.
    this.sessions.set(session.id, session);
    this.stale = true;
    return this.ensureLoaded(session, load, caller, gone);
  }

  /** `loading` within {@link HostTimings.loadSoftMs}, else `load-slow`: the load runs on with no waiter. */
  private softWait(loading: Promise<GuardResult>): Promise<GuardResult> {
    return new Promise<GuardResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        loading.catch(() => {});
        reject(new AgentHostError('load-slow'));
      }, this.timings.loadSoftMs);
      loading.then(
        (guard) => {
          clearTimeout(timer);
          resolve(guard);
        },
        (error: unknown) => {
          clearTimeout(timer);
          reject(error);
        },
      );
    });
  }

  // ── turns ──────────────────────────────────────────────────────────────────────────────────────────────────────

  private async runTurn(
    session: HostSession,
    turn: TurnRecord,
    text: string,
    load: LoadInput,
    attachments: readonly AttachmentInput[],
    meta: PromptMeta | undefined,
    opts: TurnOptions,
  ): Promise<TurnResult> {
    // The preparation runs on after a Stop wins the race below: it reads no linked key from then.
    const stopped = new AbortController();
    const aborted = new Promise<TurnResult>((resolve) => {
      turn.abort = (result) => {
        stopped.abort();
        resolve(result);
      };
    });
    const unsent = (end: { outcome?: TurnOutcome; failure?: ChatFailureCode }): TurnResult => ({
      turnId: turn.turnId,
      ...(end.outcome === undefined ? {} : { outcome: end.outcome }),
      ...(end.failure === undefined ? {} : { failure: chatFailure(end.failure) }),
      unsent: true,
    });
    const prepare = async (): Promise<Running | TurnResult> => {
      try {
        await this.prepared(load, stopped.signal);
        for (let attempt = 0; ; attempt++) {
          const loaded = await this.ensureLoaded(session, load, turn, () => turn.recorded !== null);
          if (loaded === null || turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded!) });
          if ('refused' in loaded) return unsent({ outcome: 'refused', failure: loaded.refused });
          let command = checkCommand(this.mode, text, session.commands);
          if (command === 'needs-list') {
            command = checkCommand(this.mode, text, await this.agentCommands(session.id));
            if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
          }
          if (command === 'refused' || command === 'needs-list') {
            return unsent({ outcome: 'refused', failure: 'slash-text' });
          }
          const running = loaded.running;
          if (session.modelId !== load.modelId) {
            // A load another caller started (a recap) set its own model: the turn's pick is set here.
            const switched = await this.switchModel(running, session, load.modelId);
            if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
            if (switched === 'slow') return unsent({ failure: 'agent-slow' });
            if (switched === 'refused') return unsent({ outcome: 'refused', failure: 'model-unavailable' });
            await this.syncBrowserImages(running, session, load.modelId);
            if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
          }
          await this.applyEffort(running, session, load.thinking);
          if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
          // Personal has no model note: the now block says what changed.
          if (this.mode !== 'personal') session.models = await this.toldModels(session);
          if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
          const endpoint = await this.opts.readEndpoint();
          if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
          if (endpoint === null) return unsent({ failure: 'inference-stopped' });
          if (sameEndpoint(endpointFingerprint(endpoint), running.fingerprint)) {
            const picked = await this.selectFor(running, session, turn, endpoint);
            if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
            if (!running.process.running) return unsent({ failure: 'agent-crashed' });
            if (picked === 'selected') {
              const perfEnabled = this.isPerfMetricsEnabled(session);
              const pendingChildOffs = perfEnabled
                ? []
                : this.activeChildSessionIds(session.id).filter((cid) => this.pendingPerfMetricsOff.has(cid));
              if (perfEnabled || this.pendingPerfMetricsOff.has(session.id)) {
                await this.resyncPerfMetrics(session, session.id, stopped.signal).catch(() => {});
                if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
                if (!running.process.running) return unsent({ failure: 'agent-crashed' });
              }
              for (const childId of pendingChildOffs) {
                if (this.isPerfMetricsEnabled(session)) break;
                if (!this.pendingPerfMetricsOff.has(childId)) continue;
                await this.resyncPerfMetrics(session, childId, stopped.signal).catch(() => {});
                if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
                if (!running.process.running) return unsent({ failure: 'agent-crashed' });
              }
              return running;
            }
            if (picked === 'unknown') return unsent({ failure: 'model-unavailable' });
            if (picked === 'socket') {
              const now = await this.opts.readEndpoint();
              return unsent({ failure: now === null ? 'inference-stopped' : 'inference-failed' });
            }
            if (picked !== 'auth') return unsent({ failure: 'model-load-failed' });
          }
          // The old process holds the old address or token: the prompt never goes to it.
          this.engineMoved();
          if (attempt > 0 || this.hasWork(turn, !this.engineLost)) return unsent({ failure: 'inference-failed' });
        }
      } catch (error) {
        return unsent({ failure: error instanceof AgentHostError ? error.code : 'agent-crashed' });
      }
    };
    const ready = await Promise.race([prepare(), aborted]);
    if (!('process' in ready)) return ready;
    if (turn.recorded !== null) return unsent({ outcome: causeOutcome(turn.recorded) });
    if (opts.sendable?.() === false) return unsent({});
    const running = ready;
    // An agent that does not take embedded resources would drop the file text and every note.
    const resources = opts.nowNote !== undefined || attachments.some((a) => a.kind !== 'image');
    if (running.embeddedContext !== true && resources) {
      return unsent({ failure: 'agent-incompatible' });
    }
    let now: NowNote | null;
    try {
      now = opts.nowNote?.() ?? null;
    } catch {
      return unsent({ failure: 'agent-crashed' });
    }
    for (const address of now?.addresses ?? []) session.ledger.addPageUrl(address);
    session.links.known(now?.addresses ?? []);
    // The app writes the message of a run: an address in it is not one the user typed.
    if (session.run === null) this.addTyped(session, opts.typed?.words ?? text);
    this.saveLedger(session);
    turn.abort = null;
    turn.phase = 'running';
    this.emitTurn(session);
    if (this.mode !== 'work' && session.run === null) this.armCap(session, turn, this.timings.chatTurnMaxMs);
    let exited = false;
    const onExit: ExitWaiter = () => {
      exited = true;
      turn.gap?.();
    };
    this.exitWaiters.add(onExit);
    try {
      // An agent that takes no embedded resources gets the ui note's lines in the text instead.
      const embedded = running.embeddedContext === true;
      const { uiNote, outputSchema } = opts;
      const words = uiNote !== undefined && !embedded ? withUiFallback(text, uiNote) : text;
      let prompt = this.mode === 'personal' ? withoutFileMarks(words) : words;
      let blocks = attachments;
      let promptMeta = meta;
      let note = this.modelNote(running, session) ?? undefined;
      let extras: PromptExtras = {
        ...(uiNote === undefined || !embedded ? {} : { uiNote }),
        ...(now === null ? {} : { nowNote: now.text }),
        ...(outputSchema === undefined ? {} : { outputSchema }),
      };
      for (;;) {
        turn.between = false;
        turn.toolSeen = false;
        turn.endSeen = false;
        const sent = running.process.client.start(
          'session/prompt',
          promptParams(session.id, prompt, blocks, promptMeta, note, extras),
          null,
        );
        turn.prompt = { client: running.process.client, id: sent.id };
        if (note !== undefined) session.noted = session.modelId;
        if (turn.continues > 0) this.opts.listener?.onAutoContinue?.(session.id, turn.continues);
        const end = await this.promptEnd(sent.reply, turn, running, () => exited);
        if (end.outcome !== 'output-limit' || this.mode !== 'work') return this.withContinues(turn, end);
        turn.between = true;
        const recordedAtReply = turn.recorded;
        turn.lengthStops = turn.toolSeen ? 1 : turn.lengthStops + 1;
        if (turn.lengthStops >= 2) return this.lengthEnd(turn, end, 'second-length', recordedAtReply);
        const block = await this.continueGate(turn, running, () => exited);
        if (block !== null) return this.lengthEnd(turn, end, block, recordedAtReply);
        turn.continues += 1;
        this.emitTurn(session);
        // An automatic continue carries none of what the turn's first prompt had.
        prompt = CONTINUE_PROMPT;
        blocks = [];
        promptMeta = undefined;
        note = undefined;
        extras = {};
      }
    } finally {
      turn.between = false;
      turn.gap = null;
      this.exitWaiters.delete(onExit);
    }
  }

  /** The addresses the user typed may be opened, also when a page gave them before. */
  private addTyped(session: HostSession, words: string): void {
    session.ledger.addUserText(words);
    if (this.mode !== 'personal') return;
    const typed = new AddressLedger();
    typed.addUserText(words);
    session.links.known(typed.members());
  }

  /**
   * What the model was told before this prompt: the host's own, else the session's stored updates (nothing known when
   * they cannot be read). After a sent note the stored updates say whether the model read it; with none to read, it did.
   */
  private async toldModels(session: HostSession): Promise<PromptModels> {
    const noted = session.noted;
    session.noted = null;
    if (session.models !== null && noted === null) return session.models;
    let text = '';
    try {
      text = await readAgentUpdates(this.opts.sessionDir?.(session.id) ?? null);
    } catch {
      text = '';
    }
    if (session.models !== null && noted !== null && text === '') return { start: session.models.start, heard: noted };
    return promptModels(text);
  }

  /**
   * The note of the model's facts when the model answering is not the one the model was last told of; null when it is,
   * and when the agent would drop the note (it takes no embedded resources).
   */
  private modelNote(running: Running, session: HostSession): string | null {
    if (this.mode === 'personal') return null;
    if (session.models?.heard === session.modelId || running.embeddedContext !== true) return null;
    const modelId = session.modelId;
    return modelSwitchNote({
      modelId,
      model: running.catalog.get(modelId) ?? null,
      contextTokens: running.models.find((m) => m.modelId === modelId)?.contextTokens ?? null,
      home: this.opts.homeDir ?? homedir(),
    });
  }

  /** The end of one `session/prompt`: the reply, or the error it got. */
  private async promptEnd(
    sent: Promise<unknown>,
    turn: TurnRecord,
    running: Running,
    exited: () => boolean,
  ): Promise<TurnResult> {
    try {
      const facts = readPromptResult(await sent);
      const counts = endsOnAnswer(facts) ? facts : null;
      return {
        turnId: turn.turnId,
        outcome: turnOutcome({ mode: this.mode, result: facts, recorded: turn.recorded }),
        ...(counts?.promptId == null ? {} : { promptId: counts.promptId }),
        ...(counts?.totalTokens == null ? {} : { totalTokens: counts.totalTokens }),
        ...(counts?.inputTokens == null ? {} : { inputTokens: counts.inputTokens }),
        ...(counts?.outputTokens == null ? {} : { outputTokens: counts.outputTokens }),
        ...(facts.structuredOutput === undefined ? {} : { value: facts.structuredOutput }),
        ...(facts.cancellationCategory === MAX_TURNS_CATEGORY ? { stepsSpent: true as const } : {}),
      };
    } catch (error) {
      if (error instanceof AcpRpcError) {
        return {
          turnId: turn.turnId,
          outcome: turnOutcome({
            mode: this.mode,
            error: { code: error.code, errorKind: error.errorKind },
            recorded: turn.recorded,
          }),
        };
      }
      if (exited() || !running.process.running || running.process.brokeProtocol) {
        return { turnId: turn.turnId, outcome: 'agent-crashed', failure: chatFailure('agent-crashed') };
      }
      return { turnId: turn.turnId, outcome: 'model-error' };
    }
  }

  private withContinues(turn: TurnRecord, end: TurnResult): TurnResult {
    return turn.continues > 0 ? { ...end, continues: turn.continues } : end;
  }

  /** A Work turn that ends on its length reply: the count, and why no continue went out. */
  private lengthEnd(
    turn: TurnRecord,
    end: TurnResult,
    noContinue: NoContinue,
    recordedAtReply: TurnEndCause | null,
  ): TurnResult {
    return {
      ...this.withContinues(turn, end),
      lengthStops: turn.lengthStops,
      noContinue,
      ...(recordedAtReply === null && turn.recorded !== null ? { late: turn.recorded } : {}),
    };
  }

  /**
   * Work, after a length reply: null when the automatic continue may go out. It waits for the agent's own end line of
   * the reply (no timer), then re-reads the endpoint. Woken by that line, the agent's exit, Stop and a stale host.
   */
  private async continueGate(turn: TurnRecord, running: Running, exited: () => boolean): Promise<NoContinue | null> {
    const check = (): NoContinue | null => {
      if (turn.recorded !== null) return turn.recorded === 'inference-lost' ? 'endpoint' : 'stop';
      if (exited() || !running.process.running || running.process.brokeProtocol) return 'agent-exit';
      if (this.stale || this.running !== running) return 'host-stale';
      return null;
    };
    let block = check();
    if (block !== null) return block;
    if (!turn.endSeen) {
      await new Promise<void>((resolve) => {
        turn.gap = resolve;
      });
      turn.gap = null;
      block = check();
      if (block !== null) return block;
    }
    try {
      await this.checkEndpoint();
    } catch {
      return 'endpoint';
    }
    return check();
  }

  private finishTurn(session: HostSession, turn: TurnRecord, result: TurnResult): void {
    if (
      result.outcome === 'cancelled' ||
      result.outcome === 'interrupted' ||
      result.outcome === 'agent-crashed' ||
      result.outcome === 'denied'
    ) {
      turn.cancelled = true;
      this.cancelSpawnedHelpers(session, turn.turnId, (entry) => entry.turn === turn);
    }
    if (turn.capTimer !== null) clearTimeout(turn.capTimer);
    if (turn.graceTimer !== null) clearTimeout(turn.graceTimer);
    if (session.turn === turn) session.turn = null;
    this.endCompaction(session);
    this.endHookRun(session);
    this.closeOwned(session, (o) => o.kind === 'turn' && o.turn === turn, 'cancelled');
    this.endBrowserOwner(session, turn.turnId);
    this.opts.listener?.onTurn?.(session.id, null);
    this.opts.listener?.onTurnEnd?.(session.id, result);
    // A wake whose first lines came in the stdout chunk of this turn's reply shows from here.
    if (session.wake !== null && session.turn === null) this.emitTurn(session);
    this.emitState();
    this.idleStep();
  }

  private armCap(session: HostSession, turn: TurnRecord, ms: number): void {
    turn.capLeft = ms;
    turn.capFrom = this.now();
    turn.capTimer = setTimeout(() => this.cancelTurn(session, 'turn-timeout'), ms);
  }

  /**
   * A compaction or a browser wait on the user holds the Chat cap: the time left is kept, and the cap runs on from it
   * when nothing holds it.
   */
  private pauseCap(turn: TurnRecord): void {
    if (turn.capTimer === null || turn.capLeft === null) return;
    clearTimeout(turn.capTimer);
    turn.capTimer = null;
    turn.capLeft = Math.max(0, turn.capLeft - (this.now() - turn.capFrom));
  }

  private resumeCap(session: HostSession, turn: TurnRecord): void {
    if (turn.capTimer !== null || turn.capLeft === null || turn.phase !== 'running' || turn.capHolds > 0) return;
    this.armCap(session, turn, turn.capLeft);
  }

  /** Chat: a browser wait on the user starts (`on`) or ends; the first pauses the cap, the last lets it run on. */
  private holdCap(session: HostSession, turn: TurnRecord, on: boolean): void {
    if (this.mode === 'work') return;
    if (on) {
      turn.capHolds += 1;
      if (turn.capHolds === 1) this.pauseCap(turn);
      return;
    }
    if (turn.capHolds === 0) return;
    turn.capHolds -= 1;
    if (turn.capHolds === 0 && session.turn === turn && session.compaction === null) this.resumeCap(session, turn);
  }

  private onCompaction(session: HostSession, update: CompactionUpdate): void {
    const turn = session.turn;
    if (update.kind !== 'started') {
      if (update.kind === 'completed' && session.models !== null) {
        session.models = { start: session.models.start, heard: session.models.start };
      }
      if (turn !== null) this.resumeCap(session, turn);
      if (session.op?.kind === 'compact') {
        if (session.compaction !== null && session.compaction.reason !== undefined) {
          const { phase, startedAt, tokensBefore } = session.compaction;
          session.compaction = {
            phase,
            startedAt,
            ...(tokensBefore === undefined ? {} : { tokensBefore }),
          };
          this.opts.listener?.onCompaction?.(session.id, { ...session.compaction });
        }
        return;
      }
      this.endCompaction(session);
      return;
    }
    if (turn !== null) this.pauseCap(turn);
    this.endHookRun(session);
    const manual = session.op?.kind === 'compact' ? session.compaction : null;
    session.compaction = {
      phase: manual === null ? 'running' : manual.phase,
      startedAt: manual === null ? this.now() : manual.startedAt,
      ...(update.tokensUsed === null ? {} : { tokensBefore: update.tokensUsed }),
      ...(update.reason === null ? {} : { reason: update.reason }),
    };
    this.opts.listener?.onCompaction?.(session.id, { ...session.compaction });
  }

  private endHookRun(session: HostSession): void {
    if (session.hookRun === null) return;
    session.hookRun = null;
    this.syncMemoryGuardActive();
    this.opts.listener?.onHookRun?.(session.id, null);
  }

  /** A manual run's state ends only with its `end`: its end line and the agent's exit come before its reply. */
  private endCompaction(session: HostSession, end?: CompactOutcome): void {
    if (end === undefined && (session.compaction === null || session.op?.kind === 'compact')) return;
    session.compaction = null;
    this.opts.listener?.onCompaction?.(session.id, null, end);
  }

  private async runCompact(session: HostSession, op: OpRecord, load: LoadInput): Promise<CompactOutcome> {
    try {
      await this.prepared(load);
      let running: Running | null = null;
      for (let attempt = 0; running === null; attempt++) {
        const loaded = await this.ensureLoaded(session, load, op, () => op.stopping);
        if (loaded === null) return 'stopped';
        if ('refused' in loaded) return 'failed';
        const endpoint = await this.opts.readEndpoint();
        if (op.stopping) return 'stopped';
        if (endpoint === null) return 'failed';
        if (sameEndpoint(endpointFingerprint(endpoint), loaded.running.fingerprint)) {
          running = loaded.running;
        } else {
          // The old process holds the old address or token: restart it once when nothing else runs on it.
          this.engineMoved();
          if (attempt > 0 || this.hasWork(op)) return 'failed';
        }
      }
      op.sent = true;
      await running.process.client.request('_x.ai/compact_conversation', { sessionId: session.id }, null);
      return 'compacted';
    } catch (error) {
      if (op.stopping) return 'stopped';
      if (error instanceof AgentHostError && error.code === 'load-slow') return 'load-slow';
      return error instanceof AcpRpcError && error.kind === 'compact_cancelled' ? 'stopped' : 'failed';
    }
  }

  private async runRewind(
    session: HostSession,
    op: OpRecord,
    load: LoadInput,
    input: RewindInput,
  ): Promise<RewindHostEnd> {
    try {
      await this.prepared(load);
      const loaded = await this.ensureLoaded(session, load, op, () => false);
      if (loaded === null) return { outcome: 'stopped' };
      if ('refused' in loaded) return { outcome: 'failed', failure: loaded.refused };
      const running = loaded.running;
      const execute = async (force: boolean) =>
        readRewindResult(
          await running.process.client.request(
            '_x.ai/rewind/execute',
            { sessionId: session.id, targetPromptIndex: input.target, force, mode: REWIND_MODES[input.mode] },
            null,
          ),
        );
      const shown = new Map(input.files.map((file) => [file.path, file.state]));
      const checkFiles = async (): Promise<RewindHostEnd | string[]> => {
        const check = await execute(false);
        if (check === null || (check.error && check.files.every((file) => file.state === 'clean'))) {
          return { outcome: 'refused' };
        }
        const changed = check.files.some((file) => {
          const was = shown.get(file.path);
          return was === undefined || (was === 'clean' && file.state !== 'clean');
        });
        return changed ? { outcome: 'changed' } : check.files.map((file) => file.path);
      };
      let restores: string[] = [];
      if (input.mode !== 'conversation') {
        const check = await checkFiles();
        if (!Array.isArray(check)) return check;
        restores = check;
      }
      if (input.mode !== 'files') {
        const ends = await Promise.all([
          ...input.tasks.map((task) => this.stopTask(session.id, task, 'teardown')),
          ...input.schedules.map((schedule) => this.requestScheduleDelete(running, session.id, schedule)),
          ...input.runs.map((runId) => this.stopRunAs(session.id, runId, 'you')),
        ]);
        if (ends.includes('failed')) return { outcome: 'tasks' };
        // The work being stopped runs until its stop and can write a file the last check found clean.
        if (input.mode === 'all' && ends.length > 0) {
          const check = await checkFiles();
          if (!Array.isArray(check)) return check;
          restores = check;
        }
      }
      op.sent = true;
      if (input.mode !== 'files') session.models = null;
      const reply = await execute(true);
      if (reply === null || !reply.success) return { outcome: 'refused' };
      let browserCloseFailed = false;
      if (input.mode !== 'files' && this.opts.browser !== undefined) {
        const closeOnce = async (): Promise<boolean> => {
          try {
            return (await this.opts.browser?.closeTab(session.id)) !== false;
          } catch {
            return false;
          }
        };
        if (!(await closeOnce()) && !(await closeOnce())) {
          browserCloseFailed = true;
        }
      }
      const failed = restores.filter((path) => !reply.reverted.includes(path));
      if (failed.length > 0) {
        return {
          outcome: 'partial',
          restored: reply.reverted.length,
          failed,
          ...(browserCloseFailed ? { browserCloseFailed: true as const } : {}),
        };
      }
      return {
        outcome: 'done',
        restored: reply.reverted.length,
        ...(browserCloseFailed ? { browserCloseFailed: true as const } : {}),
      };
    } catch (error) {
      if (error instanceof AgentHostError) return { outcome: 'failed', failure: error.code };
      if (error instanceof AcpRpcError) return { outcome: 'refused' };
      return { outcome: 'stopped' };
    }
  }

  private async runRecap(session: HostSession, wait: RecapWait, load: LoadInput): Promise<void> {
    const gone = (): boolean => session.recap !== wait;
    try {
      await this.prepared(load);
      let running: Running | null = null;
      for (let attempt = 0; running === null; attempt++) {
        if (gone()) return;
        const loaded = await this.ensureLoaded(session, load, wait, gone);
        if (loaded === null) return;
        const endpoint = 'refused' in loaded ? null : await this.opts.readEndpoint();
        if (gone()) return;
        if ('refused' in loaded || endpoint === null) {
          this.endRecap(session, wait, 'failed');
          return;
        }
        if (sameEndpoint(endpointFingerprint(endpoint), loaded.running.fingerprint)) {
          running = loaded.running;
        } else {
          // The old process holds the old address or token: restart it once when nothing else runs on it.
          this.engineMoved();
          if (attempt > 0 || this.hasWork(wait)) {
            this.endRecap(session, wait, 'failed');
            return;
          }
        }
      }
      wait.timer = setTimeout(() => this.endRecap(session, wait, 'none'), this.timings.recapMs);
      let ack: { disabled: boolean } | null;
      try {
        ack = readRecapAck(
          await running.process.client.requestSoft(
            '_x.ai/recap',
            { sessionId: session.id, auto: false },
            this.timings.recapAckMs,
          ),
        );
      } catch (error) {
        this.endRecap(session, wait, error instanceof AcpSoftTimeoutError ? 'none' : 'failed');
        return;
      }
      if (ack === null) this.endRecap(session, wait, 'failed');
      else if (ack.disabled) this.endRecap(session, wait, 'off');
    } catch (error) {
      this.endRecap(
        session,
        wait,
        error instanceof AgentHostError && error.code === 'load-slow' ? 'load-slow' : 'failed',
      );
    }
  }

  /** A deleted session's recap wait ends `cancelled`, so its run stops and never loads the deleted session again. */
  private recapDeleted(sessionId: string): void {
    const session = this.sessions.get(sessionId);
    if (session?.recap != null) this.endRecap(session, session.recap, 'cancelled');
  }

  /** Ends this recap wait once; a later end, or one for a wait that was replaced, does nothing. */
  private endRecap(session: HostSession, wait: RecapWait, end: RecapEnd): void {
    if (session.recap !== wait) return;
    session.recap = null;
    if (wait.timer !== null) clearTimeout(wait.timer);
    wait.settle(end);
    this.opts.listener?.onRecap?.(session.id, null, end);
    this.idleStep();
  }

  /** `_x.ai/scheduler/delete` (soft): `failed` when the agent gave no answer in time or an error answer. */
  private async requestScheduleDelete(
    running: Running,
    sessionId: string,
    scheduleId: string,
  ): Promise<ScheduleDelete> {
    try {
      const end = readScheduleDelete(
        await running.process.client.requestSoft(
          '_x.ai/scheduler/delete',
          { sessionId, taskId: scheduleId },
          this.timings.scheduleDeleteMs,
        ),
      );
      return end ?? 'failed';
    } catch {
      return 'failed';
    }
  }

  /** Stop of a manual compaction: `session/cancel` once the request went out (the agent's no-turn path), else none. */
  private stopCompact(session: HostSession): boolean {
    const op = session.op;
    if (op === null || op.kind !== 'compact') return false;
    if (op.stopping) return true;
    op.stopping = true;
    if (session.compaction !== null) {
      session.compaction = { ...session.compaction, phase: 'stopping' };
      this.opts.listener?.onCompaction?.(session.id, { ...session.compaction });
    }
    const running = this.running;
    if (op.sent && running !== null) {
      try {
        running.process.client.notify('session/cancel', { sessionId: session.id });
      } catch {
        // The process is gone: the run ends at its exit.
      }
    }
    return true;
  }

  /** Stops and revokes cards, grants and browser jobs of standalone helpers spawned by a cancelled turn or wake. */
  private cancelSpawnedHelpers(
    session: HostSession,
    parentOwner: string,
    match: (entry: HelperOwnerRecord) => boolean,
  ): void {
    this.browserOwner(session, parentOwner).stopped = true;
    for (const [childId, entry] of session.helperOwners) {
      if (!match(entry)) continue;
      entry.cancelled = true;
      const helperOwner = helperOwnerId(childId);
      this.closeOwned(session, (o) => o.kind === 'helper' && o.childId === childId, 'cancelled');
      this.opts.browser?.cancelCalls(session.browserKey, helperOwner, { dropGrants: true, pause: true });
      const helperState = this.browserOwner(session, helperOwner);
      if (!helperState.stopped) entry.inheritedParentStop = true;
      helperState.stopped = true;
      this.opts.browser?.stopOwner?.(session.browserKey, helperOwner, helperState.stopReason ?? null);
    }
  }

  private cancelTurn(session: HostSession, cause: TurnEndCause): void {
    const turn = session.turn;
    if (turn === null) return;
    turn.cancelled = true;
    if (turn.recorded === null) turn.recorded = cause;
    this.closeOwned(session, (o) => o.kind === 'turn' && o.turn === turn, 'cancelled');
    this.opts.browser?.ownerEnded(session.browserKey, turn.turnId);
    this.cancelSpawnedHelpers(session, turn.turnId, (entry) => entry.turn === turn);
    // No prompt is in flight: nothing goes to the agent, and the turn ends on its length reply.
    if (turn.between) {
      turn.gap?.();
      return;
    }
    if (turn.abort !== null) {
      turn.select?.abort();
      turn.abort({ turnId: turn.turnId, outcome: causeOutcome(turn.recorded), unsent: true });
      turn.abort = null;
      return;
    }
    if (turn.phase === 'cancelling') return;
    turn.phase = 'cancelling';
    this.emitTurn(session);
    const running = this.running;
    if (running === null) return;
    try {
      running.process.client.notify('session/cancel', { sessionId: session.id });
    } catch {
      return;
    }
    turn.graceTimer = setTimeout(() => {
      if (session.turn === turn && this.running === running) {
        void running.process.kill(this.timings.stopTermMs, true);
      }
    }, this.timings.cancelReplyMs);
  }

  /**
   * Asks the engine to put the session's model in memory. The agent process exiting during the call aborts it: the
   * prompt can no longer go to that process.
   */
  private async selectFor(
    running: Running,
    session: HostSession,
    turn: TurnRecord,
    endpoint: SelectTarget,
  ): Promise<SelectAnswer> {
    const select = new AbortController();
    turn.select = select;
    const live = (): boolean => session.turn === turn && turn.recorded === null && turn.select === select;
    const show = setTimeout(() => {
      if (!live()) return;
      turn.wait = 'model';
      this.emitTurn(session);
    }, this.timings.modelWaitShowMs);
    const onExit: ExitWaiter = () => {
      if (!running.process.running) select.abort();
    };
    this.exitWaiters.add(onExit);
    try {
      if (!running.process.running) return 'aborted';
      return await selectModel(endpoint, session.modelId, {
        maxMs: this.timings.modelSelectMaxMs,
        signal: select.signal,
      });
    } finally {
      this.exitWaiters.delete(onExit);
      clearTimeout(show);
      const shown = turn.wait !== null;
      if (live() && shown) {
        turn.wait = null;
        this.emitTurn(session);
      }
      turn.wait = null;
      turn.select = null;
    }
  }

  private closeInteractions(session: HostSession, reason: 'cancelled' | 'expired'): void {
    this.closeOwned(session, () => true, reason);
  }

  /**
   * Withdraws the open requests, stops the `fill_login` calls ({@link loginStop}) and revokes pending Work web grants
   * whose owner matches.
   */
  private closeOwned(session: HostSession, match: (owner: Owner) => boolean, reason: 'cancelled' | 'expired'): void {
    for (const [id, open] of session.interactions) {
      if (!match(open.owner)) continue;
      session.interactions.delete(id);
      open.settle(open.withdrawn);
      this.opts.listener?.onInteractionClosed?.(session.id, id, reason);
      this.mcpClosed(session, open.interaction, open.withdrawn, reason);
    }
    session.loginStops = session.loginStops.filter((entry) => {
      if (!match(entry.owner)) return true;
      entry.stop.abort();
      return false;
    });
    this.revokeOwnedGrants(session, match);
  }

  /** A typed turn that owns an answered or withdrawn card (or spawned the denied helper) ends as `denied`; a run or wake records nothing. */
  private recordDenied(session: HostSession, owner: Owner, cause: TurnEndCause = 'denied'): void {
    if (owner.kind === 'turn' && session.turn === owner.turn && owner.turn.recorded === null) {
      owner.turn.recorded = cause;
      this.cancelSpawnedHelpers(session, owner.turn.turnId, (entry) => entry.turn === owner.turn);
    } else if (
      owner.kind === 'helper' &&
      session.turn !== null &&
      session.turn.recorded === null &&
      session.helperOwners.get(owner.childId)?.turn === session.turn
    ) {
      session.turn.recorded = cause;
      this.cancelSpawnedHelpers(session, session.turn.turnId, (entry) => entry.turn === session.turn);
    }
  }

  /** Auto's count of an owner: the typed turn's (including helpers it spawned while active), or the session's for runs, wakes and background helpers; null for a gone turn. */
  private countOf(session: HostSession, owner: Owner): ApprovalCount | null {
    if (owner.kind === 'turn') return session.turn === owner.turn ? owner.turn : null;
    if (owner.kind === 'helper') {
      const turn = session.helperOwners.get(owner.childId)?.turn ?? null;
      if (turn !== null && session.turn === turn) return turn;
    }
    return session.bg;
  }

  // ── workflow runs and the wake turn ──────────────────────────────────────────────────────────────────────────

  /**
   * The highest revision wins; a run is live while its status is `active`, and leaving `active` closes its cards and
   * moves it to the ended list, where later revisions (a drain, a stop of a paused run) still reach it. `agentMs`: the
   * agent's stamp of the update's line.
   */
  private onWorkflow(session: HostSession, update: WorkflowUpdate, agentMs: number | null): void {
    const seen = session.revisions.get(update.runId);
    if (seen !== undefined && update.revision <= seen) return;
    session.revisions.set(update.runId, update.revision);
    session.runNames.set(update.runId, update.name);
    this.readRunStateSoon(session, update.runId);
    const due = session.runWake;
    if (due?.runId === update.runId) {
      if (REPORTED.has(update.status)) due.revision = update.revision;
      else session.runWake = null;
    }
    const live = session.runs.get(update.runId);
    const ended = session.endedRuns.get(update.runId);
    if (update.status === 'active') {
      if (live !== undefined) {
        if (live.name === update.name) return;
        live.name = update.name;
        this.emitRuns(session);
        return;
      }
      this.opts.browser?.ownerResumes(session.browserKey, runOwnerId(update.runId));
      if (ended !== undefined) {
        clearStopTimer(ended);
        session.endedRuns.delete(update.runId);
      }
      session.runs.set(update.runId, {
        name: update.name,
        status: update.status,
        stopping: false,
        stopBy: null,
        stopTimer: null,
        by: null,
        toolVerb: null,
      });
      this.clearIdle();
      this.syncMemoryGuardActive();
      this.emitRuns(session);
      this.emitState();
      return;
    }
    const run = live ?? ended;
    if (run === undefined) return;
    const waited = runsWait(session);
    // A run that waited has no watcher left to send a drain update: its stop is over once no agent of it runs.
    const drained =
      update.lastEvent === 'workflow_outcome_ignored' ||
      (WAITING.has(run.status) && !session.tracker.runHelping(update.runId));
    run.name = update.name;
    if (update.status !== run.status) {
      const mover = this.runMover(session, update.runId, run, update.status);
      if (!REPORTED.has(run.status) && this.agentWakes(session, update.runId, update.status, run, mover)) {
        session.runWake = {
          runId: update.runId,
          revision: update.revision,
          since: agentMs,
          behind: session.wakeDue !== null,
        };
      }
      if (mover !== null) run.by = mover;
      run.status = update.status;
      run.toolVerb = null;
    }
    if (run.stopping && (update.status !== 'cancelled' || drained)) endStopping(run);
    if (live === undefined) {
      if (RUN_ENDS.has(update.status)) this.endBrowserOwner(session, runOwnerId(update.runId));
      this.emitRuns(session);
      if (runsWait(session) !== waited || session.runWake !== due) this.idleStep();
      return;
    }
    session.runs.delete(update.runId);
    session.endedRuns.set(update.runId, run);
    for (const [runId, old] of session.endedRuns) {
      if (session.endedRuns.size <= ENDED_RUNS_KEPT) break;
      clearStopTimer(old);
      session.endedRuns.delete(runId);
    }
    // First, so the ops queued before it (this update's line) reach the page with it.
    this.emitRuns(session);
    this.closeOwned(session, (o) => o.kind === 'run' && o.runId === update.runId, 'cancelled');
    if (RUN_ENDS.has(update.status)) this.endBrowserOwner(session, runOwnerId(update.runId));
    else this.opts.browser?.ownerWaits(session.browserKey, runOwnerId(update.runId));
    this.emitState();
    this.idleStep();
  }

  /**
   * The agent queues a wake turn for a run that reached a reportable status (grok `run_loop.rs`
   * `WorkflowCompletionTurn`), unless the run is marked reported (the main agent's own stop, or Stop run here), the
   * goal loop runs, or a wake of a run is queued or running already. Its cancel barrier needs a `cancelTrigger`,
   * which this host never sends. Only the run's watcher queues it, as it ends (grok `manager.rs`): a stop of a run
   * that waits finds it ended once the run's helpers did, while a stop during a pause's drain is what it reports.
   */
  private agentWakes(
    session: HostSession,
    runId: string,
    status: string,
    run: RunRecord,
    mover: RunBy | null,
  ): boolean {
    if (!REPORTED.has(status) || (status === 'cancelled' && run.stopping) || mover === 'main-agent') return false;
    if (status === 'cancelled' && WAITING.has(run.status) && !session.tracker.runHelping(runId)) return false;
    if (session.goal === 'active') return false;
    return session.runWake === null && session.wake?.runId == null;
  }

  /**
   * A `turn_completed` while a run's wake is queued: that wake ran (the host took it for another turn), or a turn
   * that started after the run's end reported the run at its start (grok `drain_between_turn_completions`), so the
   * agent drops its queued wake. A turn that started before the run's end, or that has no times, ends nothing.
   */
  private runWakeEnds(session: HostSession, line: UpdateLine): boolean {
    const due = session.runWake;
    if (due === null) return false;
    const promptId = typeof line.update.prompt_id === 'string' ? line.update.prompt_id : '';
    if (!promptId.startsWith(`${WORKFLOW_WAKE_PREFIX}${due.runId}-`)) {
      if (session.goal === 'active' || due.since === null) return false;
      const at = line.meta?.agentTimestampMs;
      const elapsed = line.update.elapsed_ms;
      if (typeof at !== 'number' || typeof elapsed !== 'number' || at - elapsed <= due.since) return false;
    }
    session.runWake = null;
    return true;
  }

  /** Reads a run's `state.json` {@link RUN_STATE_READ_MS} after its last new revision, through the reader's rules. */
  private readRunStateSoon(session: HostSession, runId: string): void {
    if (this.mode !== 'work' || this.opts.sessionDir === undefined || this.closed) return;
    const pending = session.runStateTimers.get(runId);
    if (pending !== undefined) clearTimeout(pending);
    const timer = setTimeout(() => {
      session.runStateTimers.delete(runId);
      if (this.sessions.get(session.id) !== session) return;
      const dir = this.opts.sessionDir?.(session.id) ?? null;
      if (dir === null) return;
      void readRunState(dir, runId).then((read) => {
        if (read === null || this.closed || this.sessions.get(session.id) !== session) return;
        this.opts.listener?.onRunState?.(session.id, read.state, read.fileTs);
      });
    }, this.timings.runStateMs);
    timer.unref?.();
    session.runStateTimers.set(runId, timer);
  }

  /**
   * Who moved a run to `status`: this host's stop (a cancel), the main agent's pause or stop call of it, or a typed
   * `/workflow` command whose name picks it. Null when none of them did.
   */
  private runMover(session: HostSession, runId: string, run: RunRecord, status: string): RunBy | null {
    if (run.stopping && run.stopBy !== null && status === 'cancelled') return run.stopBy;
    if (run.toolVerb !== null && verbMoves(run.toolVerb, status)) return 'main-agent';
    const typed = session.turn?.runCommand ?? null;
    if (typed !== null && verbMoves(typed.verb, status) && runsNamed(typed.name, session.runNames).includes(runId)) {
      return 'you';
    }
    return null;
  }

  /**
   * Work: a `workflow` call of the main agent that pauses or stops a run marks that run, so its next status names the
   * main agent and starts no wake. When the call's input came only after the run moved, its end does both.
   */
  private trackRunCall(session: HostSession, update: Record<string, unknown>): void {
    const line = readWorkflowCall(update);
    if (line === null) return;
    let call = session.runCalls.get(line.toolCallId);
    if (call === undefined) {
      if (line.tool !== WORKFLOW_TOOL) return;
      call = { verb: null, runId: null };
      session.runCalls.set(line.toolCallId, call);
    }
    if (call.verb === null && line.control !== null) {
      call.verb = line.control.verb;
      call.runId = findRun(line.control.key, session.runNames);
      const run = call.runId === null ? undefined : session.runs.get(call.runId);
      if (run !== undefined) run.toolVerb = call.verb;
    }
    if (line.ended === null) return;
    session.runCalls.delete(line.toolCallId);
    if (call.verb === null || call.runId === null) return;
    const live = session.runs.get(call.runId);
    if (live !== undefined) {
      if (line.ended === 'failed' && live.toolVerb === call.verb) live.toolVerb = null;
      return;
    }
    const ended = session.endedRuns.get(call.runId);
    if (line.ended === 'failed' || ended === undefined || ended.by !== null || !verbMoves(call.verb, ended.status)) {
      return;
    }
    ended.by = 'main-agent';
    if (session.runWake?.runId === call.runId) {
      session.runWake = null;
      this.idleStep();
    }
    this.emitRuns(session);
  }

  /**
   * A content update with no typed prompt open starts the wake turn. When it comes in the stdout chunk of the typed
   * turn's reply, the typed turn has not ended yet: the wake shows once it has ({@link finishTurn}).
   */
  private startWake(session: HostSession): void {
    const startedAt = this.now();
    const run = session.runWake !== null && !session.runWake.behind ? session.runWake : null;
    const wake: WakeRecord = {
      turnId: randomUUID(),
      startedAt,
      phase: 'running',
      runId: run?.runId ?? null,
      promptId: null,
    };
    session.wake = wake;
    const due = session.wakeDue;
    session.wakeDue = null;
    if (run !== null) session.runWake = null;
    else if (session.runWake !== null) session.runWake.behind = false;
    this.clearIdle();
    this.syncMemoryGuardActive();
    if (session.turn === null) this.emitTurn(session);
    this.emitState();
    // The report names the row by its `ts`: it reaches the page before the row, so the row never shows another title.
    const reported = session.tracker.wakeStarted(startedAt);
    if (reported) this.activityNow(session);
    const promptId =
      run !== null
        ? `${WORKFLOW_WAKE_PREFIX}${run.runId}-${run.revision}`
        : due !== null
          ? wakePromptId(due)
          : reported
            ? NOTIFICATIONS_WAKE
            : null;
    wake.promptId = promptId;
    // The agent writes a wake's prompt to disk only. Without this line the live transcript has no wake row, and the
    // answer joins the turn before it. A wake nothing made due gets its cause from its `turn_completed`; one after
    // monitor events is the agent's drain of them until then.
    this.opts.listener?.onUpdate?.(session.id, {
      xai: false,
      update: {
        sessionUpdate: 'user_message_chunk',
        content: { type: 'text', text: '' },
        _meta: { hideFromScrollback: true, ...(promptId === null ? {} : { [WAKE_PROMPT_ID]: promptId }) },
      },
      meta: { agentTimestampMs: startedAt },
    });
    // After the row: the runs event carries the row's op, so the report's home never moves.
    if (run !== null) this.emitRuns(session);
  }

  /** A schedule that was removed, as a one-time one is after its run, goes on no more: its run is finished work. */
  private wakeStart(session: HostSession, promptId: string | null): WakeStart {
    switch (wakeCause(promptId)) {
      case 'notifications':
        return 'event';
      case 'subagent': {
        const subagent = promptId?.slice(SUBAGENT_WAKE_PREFIX.length) ?? '';
        const schedule = session.scheduledRuns.get(subagent);
        session.scheduledRuns.delete(subagent);
        return schedule !== undefined && session.tracker.hasSchedule(schedule) ? 'event' : 'finished';
      }
      case 'task':
      case 'workflow':
        return 'finished';
      default:
        return 'other';
    }
  }

  /** `promptId`: what its `turn_completed` names, when one ended it. */
  private endWake(session: HostSession, result: TurnResult, promptId: string | null = null): void {
    const wake = session.wake;
    if (wake === null) return;
    const start = this.wakeStart(session, promptId ?? wake.promptId);
    if (result.outcome === 'cancelled' || result.outcome === 'interrupted' || result.outcome === 'agent-crashed') {
      wake.cancelled = true;
      this.cancelSpawnedHelpers(session, wake.turnId, (entry) => entry.wake === wake);
    }
    session.wake = null;
    this.endHookRun(session);
    this.closeOwned(session, (o) => o.kind === 'wake', 'cancelled');
    this.endBrowserOwner(session, wake.turnId);
    if (session.turn === null) this.opts.listener?.onTurn?.(session.id, null);
    this.opts.listener?.onTurnEnd?.(session.id, { ...result, wake: start });
    this.emitState();
    this.idleStep();
  }

  private emitRuns(session: HostSession): void {
    this.opts.listener?.onRuns?.(session.id, runViews(session));
  }

  /** The page gets the live facts once the time since this first change passed: ten ticks in it make one event. */
  private activityChanged(session: HostSession): void {
    if (session.activityTimer !== null || this.closed) return;
    session.activityTimer = setTimeout(() => {
      session.activityTimer = null;
      if (this.sessions.get(session.id) !== session) return;
      this.opts.listener?.onActivity?.(session.id, this.liveOf(session));
    }, this.timings.activityEveryMs);
    session.activityTimer.unref?.();
  }

  /**
   * A press of the user (Stop) changed the live facts: they go to the page now, not at the next window's end, so the
   * row reads Stopping… while the press is fresh. A pending window still fires.
   */
  private activityNow(session: HostSession): void {
    if (this.closed) return;
    this.opts.listener?.onActivity?.(session.id, this.liveOf(session));
  }

  /** The session's live facts for the page: the tracker's, with where each Delete of a schedule is. */
  private liveOf(s: HostSession): LiveActivity {
    const deleting = new Map<string, ScheduleDeleting>();
    for (const [id, record] of s.deleting) deleting.set(id, record.phase);
    return s.tracker.live(deleting, this.running?.messagesOff === true);
  }

  /** Work: a teed line may announce a wake, or start or end a helper, a command, a monitor or a schedule. */
  private trackWork(session: HostSession, line: UpdateLine): void {
    const due = wakeDueOf(line);
    if (due !== null) session.wakeDue = due;
    // Read before the tracker takes the line: a schedule whose run ended no longer names that run.
    const schedule = due?.kind === 'subagent' ? session.tracker.scheduleOf(due.subagentId) : null;
    if (due?.kind === 'subagent' && schedule !== null) session.scheduledRuns.set(due.subagentId, schedule);
    const ticked = session.tracker.tickedCount();
    const tasks = session.tracker.tasksVersion();
    const schedules = session.tracker.schedulesVersion();
    const agents = session.tracker.agentsVersion();
    const moved = (): boolean =>
      session.tracker.tasksVersion() !== tasks ||
      session.tracker.schedulesVersion() !== schedules ||
      session.tracker.agentsVersion() !== agents;
    const applied = session.tracker.apply(line);
    if (session.tracker.agentsVersion() !== agents) this.agentsSettled(session);
    if (!applied) {
      if (moved()) this.activityChanged(session);
      return;
    }
    if (session.tracker.tickedCount() !== ticked || moved()) this.activityChanged(session);
    this.workChanged(session);
  }

  /** Work: the agents of the session the tracker no longer runs have ended, for their kept lines and views. */
  private agentsSettled(session: HostSession): void {
    this.watches?.settle(session.id, (child) => session.tracker.agent(child)?.childId === child);
    for (const childId of session.helperOwners.keys()) {
      if (session.tracker.agent(childId)?.childId === childId) continue;
      session.helperOwners.delete(childId);
      this.closeOwned(session, (o) => o.kind === 'helper' && o.childId === childId, 'cancelled');
      this.endBrowserOwner(session, helperOwnerId(childId));
    }
  }

  /** What runs in the session changed: the list dot, the mode state and the idle timer follow. */
  private workChanged(session: HostSession): void {
    this.opts.listener?.onWork?.(session.id);
    this.emitState();
    this.idleStep();
  }

  // ── agent → client ─────────────────────────────────────────────────────────────────────────────────────────────

  private onNotification(proc: AgentProcess, method: string, params: unknown): void {
    if (this.running !== null && this.running.process !== proc) return;
    if (method === '_x.ai/mcp/server_status') {
      const status = readServerStatus(params);
      if (status === null) return;
      if (status.status !== 'ready') {
        this.webServerLost(status.sessionId, status.name);
        return;
      }
      let set = this.readyServers.get(status.sessionId);
      if (set === undefined) {
        set = new Set();
        this.readyServers.set(status.sessionId, set);
      }
      set.add(status.name);
      const waiters = this.readyWaiters.get(status.sessionId);
      if (waiters !== undefined) {
        const left = waiters.filter((w) => !w());
        if (left.length === 0) this.readyWaiters.delete(status.sessionId);
        else this.readyWaiters.set(status.sessionId, left);
      }
      return;
    }
    if (method === '_x.ai/mcp/elicit_complete') {
      this.linkDone(params);
      return;
    }
    const message = readSessionUpdate(method, params);
    if (message === null) return;
    const asked = message.xai ? readAskSignal(message.update) : null;
    if (asked !== null) {
      if (asked.kind === 'resolved' && asked.toolCallId !== null) this.expireAsk(message.sessionId, asked.toolCallId);
      return;
    }
    const session = this.sessions.get(message.sessionId);
    if (session === undefined) {
      // A helper's own line: its call leaves the folder, its output is checked for keys, it says what the helper
      // does now, and the Agent view keeps it.
      const parent = this.mode === 'work' ? this.children.get(message.sessionId) : undefined;
      if (parent !== undefined) {
        this.trackCall(parent, message.update, message.sessionId);
        this.checkPrinted(parent, message.update);
        if (updateReadsMail(message.update)) this.markMailRead(parent);
        this.recordWebResult(parent, message.update);
        if (parent.tracker.childLine(message.sessionId, message.update)) this.activityChanged(parent);
        const line: UpdateLine = { xai: message.xai, update: message.update, meta: message.meta };
        if (liveFilter(line, { turnRunning: false, modelId: '' }) === 'pass') {
          const running = parent.tracker.agent(message.sessionId)?.childId === message.sessionId;
          this.watches?.line(parent.id, message.sessionId, line, running);
        }
        return;
      }
      // The agent runs `session_start` hooks while `session/new` is still open: their stored lines (the batch, then
      // a `hook_annotation` for each hook's own message) reach the conversation once the service holds it.
      const early: UpdateLine = { xai: message.xai, update: message.update, meta: withoutCount(message.meta) };
      const hook = message.xai ? readHookRun(message.update) : null;
      const start = hook?.kind === 'ended' && hook.event === 'session_start';
      const note =
        message.xai && message.update.sessionUpdate === 'hook_annotation' && this.startedEarly.has(message.sessionId);
      if (
        this.sessionsNew > 0 &&
        (start || note) &&
        liveFilter(early, { turnRunning: false, modelId: '' }) === 'pass'
      ) {
        if (start) this.startedEarly.add(message.sessionId);
        this.opts.listener?.onUpdate?.(message.sessionId, early);
      }
      return;
    }
    if (!message.xai && message.update.sessionUpdate === 'available_commands_update') {
      // The list is the host's alone (never stored, never an entry). But after each answer the agent re-sends this
      // line to carry the answer's token count (`_meta.totalTokens`, `AdvertiseTrigger::UsageMeta`): taking it would
      // leave the context count on the stored estimate, so a line with a count in a turn goes on to the reducer.
      const rows = readCommandsUpdate(message.update);
      if (rows !== null) this.setCommands(session, readCommands(withoutAppWorkflow(rows, this.appWorkflow)));
      if (typeof message.meta?.totalTokens !== 'number' || !countsMove(session)) return;
    }
    if (!message.xai && message.update.sessionUpdate === 'config_option_update') {
      // Live only, never stored: the host's alone.
      const effort = readEffortConfig(message.update.configOptions);
      session.efforts = effort?.ids ?? null;
      session.effort = effort?.current ?? null;
      return;
    }
    if (message.xai && message.update.sessionUpdate === 'subagent_progress') {
      // Live only: the agent never stores a tick, so the reducer must not see one.
      const tick = readSubagentProgress(message.update);
      if (this.mode === 'work' && tick !== null && session.tracker.progress(tick, this.now())) {
        this.activityChanged(session);
      }
      return;
    }
    if (message.xai && message.update.sessionUpdate === 'monitor_event') {
      // Live only: the agent never stores an event, so the reducer must not see one.
      const event = readMonitorEvent(message.update);
      if (this.mode !== 'work' || event === null) return;
      const description = shownCut(event.description.trim(), WAKE_DESCRIPTION_CHARS, this.cardNeedles());
      if (session.tracker.event(event.taskId, event.text, this.now(), description)) this.activityChanged(session);
      return;
    }
    if (message.xai && message.update.sessionUpdate === 'model_auto_switched') {
      // Live only, and the turn it ends stored nothing: its reason rides the turn's end, never an entry.
      const turn = session.turn;
      const line = readModelSwitch(message.update);
      if (turn === null || line === null) return;
      turn.model = {
        previous: line.previous === '' ? null : line.previous,
        next: line.next === '' ? null : line.next,
        reason: cutReason(line.reason),
      };
      if (turn.model.next === null && turn.recorded === null) turn.recorded = 'no-model';
      return;
    }
    const hookLine = message.xai ? readHookRun(message.update) : null;
    if (hookLine?.kind === 'started') {
      // Live only: the agent never stores it, so the reducer must not see it.
      const agentMs = message.meta?.agentTimestampMs;
      session.hookRun = {
        state: {
          event: hookLine.event,
          ...(hookLine.tool === null ? {} : { tool: hookLine.tool }),
          count: hookLine.count,
          startedAt: this.now(),
        },
        promptId: hookLine.promptId,
        agentMs: typeof agentMs === 'number' ? agentMs : null,
      };
      this.syncMemoryGuardActive();
      this.opts.listener?.onHookRun?.(session.id, { ...session.hookRun.state });
      return;
    }
    if (this.mode === 'work' && session.tracker.isTaskTick(message.update, message.meta)) {
      // Live only, and the call's stored result already ended its row: the reducer must not see it, nor may it start
      // a wake (the agent sends one whenever the task prints).
      this.checkPrinted(session, message.update);
      return;
    }
    if (this.mode === 'work') this.trackCall(session, message.update, session.id);
    const title = readTitle(message.update);
    if (title !== null) {
      // The thread of Personal is one conversation, and a run is named by its job.
      if (this.mode !== 'personal') this.opts.listener?.onTitle?.(session.id, title);
      return;
    }
    const line: UpdateLine = { xai: message.xai, update: message.update, meta: message.meta };
    const turnRunning = (session.turn !== null && session.turn.phase !== 'starting') || session.wake !== null;
    if (liveFilter(line, { turnRunning, modelId: session.modelId }) === 'drop') return;
    if (
      !line.xai &&
      session.wake === null &&
      WAKE_KINDS.has(String(line.update.sessionUpdate)) &&
      !this.promptOpen(session.id) &&
      session.turn?.between !== true
    ) {
      this.startWake(session);
    }
    if (!countsMove(session) && !countedEnd(line)) line.meta = withoutCount(line.meta);
    const turn = session.turn;
    if (
      turn !== null &&
      !line.xai &&
      line.update.sessionUpdate === 'tool_call' &&
      typeof line.update.toolCallId === 'string'
    ) {
      turn.toolSeen = true;
    }
    if (line.xai && line.update.sessionUpdate === 'model_changed' && typeof line.update.model_id === 'string') {
      session.modelId = line.update.model_id;
      this.opts.listener?.onModel?.(session.id, session.modelId);
      if (session.switchingModel === 0 && this.running !== null) {
        void this.syncBrowserImages(this.running, session, session.modelId);
      }
    }
    if (this.mode === 'work') {
      this.trackWork(session, line);
      this.trackRunCall(session, line.update);
    }
    if (this.mode === 'work' && line.xai && line.update.sessionUpdate === 'goal_updated') {
      session.goal = typeof line.update.status === 'string' ? line.update.status : null;
    }
    if (session.hookRun !== null && hookRunEnds(session.hookRun, line, hookLine)) this.endHookRun(session);
    if (session.run !== null) session.run.tap.onUpdate(line);
    else this.opts.listener?.onUpdate?.(session.id, line);
    if (line.xai) {
      const compaction = readCompaction(line.update);
      if (compaction !== null) this.onCompaction(session, compaction);
      else if (line.update.sessionUpdate === 'turn_completed') {
        if (turn !== null) this.resumeCap(session, turn);
        this.endCompaction(session);
      }
      const recapped = line.update.sessionUpdate;
      if (session.recap !== null && (recapped === 'session_recap' || recapped === 'session_recap_unavailable')) {
        this.endRecap(session, session.recap, recapped === 'session_recap' ? 'shown' : 'none');
      }
      const workflow = readWorkflowUpdate(line.update);
      if (workflow !== null) {
        const agentMs = line.meta?.agentTimestampMs;
        this.onWorkflow(session, workflow, typeof agentMs === 'number' ? agentMs : null);
      }
      if (line.update.sessionUpdate === 'turn_completed' && this.runWakeEnds(session, line)) {
        this.emitRuns(session);
        this.idleStep();
      }
      const child = this.mode === 'work' ? readSpawnedChild(line.update) : null;
      if (child !== null) {
        this.children.set(child, session);
        if (this.isPerfMetricsEnabled(session)) {
          void this.resyncPerfMetrics(session, child).catch(() => {});
        }
        const helper = session.tracker.agent(child);
        if (helper !== null && helper.run === null && !session.helperOwners.has(child)) {
          if (session.tracker.isScheduledRun(child, helper.subagentId)) {
            session.helperOwners.set(child, { childId: child, turn: null, wake: null, cancelled: false });
          } else {
            const parentTurn = session.turn;
            const parentWake = parentTurn === null ? session.wake : null;
            const parentOwner = parentTurn?.turnId ?? parentWake?.turnId ?? null;
            const parentState = parentOwner === null ? undefined : session.browserOwners.get(parentOwner);
            const inheritedStop = parentState?.stopped === true;
            session.helperOwners.set(child, {
              childId: child,
              turn: parentTurn,
              wake: parentWake,
              cancelled:
                (parentTurn !== null && (parentTurn.cancelled || parentTurn.recorded !== null)) ||
                parentWake?.cancelled === true,
              ...(inheritedStop ? { inheritedParentStop: true } : {}),
            });
            if (inheritedStop) {
              const helperOwner = helperOwnerId(child);
              const helperState = this.browserOwner(session, helperOwner);
              helperState.stopped = true;
              helperState.stopReason = parentState.stopReason ?? null;
              this.opts.browser?.stopOwner?.(session.browserKey, helperOwner, parentState.stopReason ?? null);
            }
          }
        }
        if (session.mailRead || session.imessageRead) this.syncWebGuardFlag();
      }
      if (this.mode === 'work' && line.update.sessionUpdate === 'scheduled_task_fired') {
        const subagentId =
          typeof line.update.subagent_id === 'string' && line.update.subagent_id !== ''
            ? line.update.subagent_id
            : null;
        if (subagentId !== null) {
          const childId = session.tracker.findBySubagentId(subagentId);
          if (childId !== null) {
            const helper = session.tracker.agent(childId);
            if (helper !== null && helper.run === null) {
              const existing = session.helperOwners.get(childId);
              if (existing !== undefined) {
                existing.turn = null;
                existing.wake = null;
                existing.cancelled = false;
                const undoInheritedStop =
                  existing.inheritedParentStop === true &&
                  !helper.stopping &&
                  !session.tracker.isHelperStopTaken(childId, helper.subagentId);
                delete existing.inheritedParentStop;
                if (undoInheritedStop) this.endBrowserOwner(session, helperOwnerId(childId));
              } else {
                session.helperOwners.set(childId, { childId, turn: null, wake: null, cancelled: false });
              }
            }
          }
        }
      }
    }
    if (turn !== null && line.xai && line.update.sessionUpdate === 'turn_completed') {
      turn.endSeen = true;
      turn.gap?.();
    }
    const wake = session.wake;
    if (wake !== null && line.xai && line.update.sessionUpdate === 'turn_completed' && !this.promptOpen(session.id)) {
      const outcome: TurnOutcome = line.update.stop_reason === 'cancelled' ? 'cancelled' : 'completed';
      const { prompt_id: promptId } = line.update;
      this.endWake(session, { turnId: wake.turnId, outcome }, typeof promptId === 'string' ? promptId : null);
    }
    if (this.mode === 'work') this.checkPrinted(session, line.update);
    if (updateReadsMail(line.update)) this.markMailRead(session);
    if (updateReadsIMessage(line.update)) this.markIMessageRead(session);
    this.recordWebResult(session, line.update);
  }

  /** Updates the session's address ledger and provider key checks from a parsed `mlx_web` result. */
  private recordWebResult(session: HostSession, update: Record<string, unknown>): void {
    const result = readWebToolResult(update);
    this.pruneGateGrantForUpdate(session, update, result !== null);
    if (result === null) return;
    if (result.kind !== 'error') session.hasRead = true;
    if (this.mode === 'personal') session.links.learn(result, session.ledger, session.turn?.turnId ?? null);
    const before = session.ledger.size;
    applyWebResult(result, {
      ledger: session.ledger,
      onKeyCheck: (provider, check) => this.opts.providers.markKeyCheck(provider, check, keyOf(session.web, provider)),
    });
    if (session.ledger.size !== before || session.ledgerDirty) this.saveLedger(session);
    if (session.run !== null) session.run.tap.onWebResult(result);
    else this.opts.listener?.onWebResult?.(session.id, result);
  }

  /**
   * Work: a provider key (current or retired) in a tool call or its output. The agent has already stored it; the
   * page is told once per provider, and the conversation's redaction keeps it out of what the page is sent.
   */
  private checkPrinted(session: HostSession, update: Record<string, unknown>): void {
    const kind = update.sessionUpdate;
    if (kind !== 'tool_call' && kind !== 'tool_call_update') return;
    for (const { provider, key } of this.opts.providers.keyNeedles()) {
      if (key === '' || session.printed.has(provider) || !holdsText(update, key, 0)) continue;
      session.printed.add(provider);
      this.opts.listener?.onNotice?.(session.id, { code: 'key-printed', tone: 'danger', provider });
    }
  }

  /**
   * A server of a session, such as `mlx_web` or `mlx_gmail`, stopped after it was ready: the host restarts before its
   * next use.
   */
  private webServerLost(sessionId: string, name: string): void {
    const session = this.sessions.get(sessionId);
    if (!sessionServers(session, this.mode, this.opts.webServer !== undefined).includes(name)) {
      return;
    }
    if (name === WEB_SERVER_NAME && session !== undefined && session.gateGrants.length > 0) {
      session.gateGrants = [];
      this.writeGate(session);
    }
    const ready = this.readyServers.get(sessionId);
    if (ready?.has(name) !== true) return;
    ready.delete(name);
    this.markStale();
  }

  private async onRequest(proc: AgentProcess, method: string, params: unknown): Promise<{ result: unknown } | null> {
    if (this.running?.process !== proc) return { result: { outcome: { outcome: 'cancelled' } } };
    if (method === 'session/request_permission') {
      const req = readPermissionRequest(params);
      if (req === null) {
        this.cancelUnknownTurns();
        return { result: { outcome: { outcome: 'cancelled' } } };
      }
      if (this.mode === 'work') return { result: await this.workPermission(proc, req) };
      if (this.mode === 'personal') return { result: this.personalPermission(req) };
      return { result: await this.chatPermission(req) };
    }
    if (method === '_x.ai/exit_plan_mode') {
      return { result: this.mode === 'work' ? await this.workPlan(proc, params) : PLAN_CANCELLED };
    }
    if (method === '_x.ai/ask_user_question') {
      return { result: this.mode === 'work' ? await this.workQuestion(proc, params) : QUESTION_CANCELLED };
    }
    if (method === '_x.ai/mcp/elicit') {
      return { result: this.mode === 'work' ? await this.workElicit(proc, params) : MCP_CANCEL };
    }
    return null;
  }

  /** A permission request the reader could not parse: fail closed on every running turn. */
  private cancelUnknownTurns(): void {
    for (const s of this.sessions.values()) if (s.turn !== null) this.cancelTurnLater(s, 'tool-refused');
  }

  private cancelTurnLater(session: HostSession, cause: TurnEndCause): void {
    if (session.turn !== null && session.turn.recorded === null) session.turn.recorded = cause;
    // Two microtasks: the first lets `answerRequest`'s `.then(...)` write the
    // permission response, and the second writes `session/cancel` before the
    // I/O poll loop can read the agent's prompt reply and clear `session.turn`.
    queueMicrotask(() => queueMicrotask(() => this.cancelTurn(session, cause)));
  }

  private hasWorkWeb(session: HostSession | undefined): boolean {
    return (
      this.mode === 'work' &&
      this.opts.webServer !== undefined &&
      session !== undefined &&
      session.ledgerFile !== null &&
      workWebEnabled(session.web)
    );
  }

  private isHelperWebRequest(session: HostSession, req: PermissionRequest): boolean {
    return req.requester !== null && this.hasWorkWeb(session) && targetsWebTool(req);
  }

  private requiresWebConsent(session: HostSession): boolean {
    const mailRead = session.mailRead || (this.opts.gmail?.hasReadMail?.(session.gmailKey) ?? false);
    if (mailRead && !session.mailRead) this.markMailRead(session);
    const imsgRead = session.imessageRead || (this.opts.imessage?.hasReadPrivate?.(session.imessageKey) ?? false);
    if (imsgRead && !session.imessageRead) this.markIMessageRead(session);
    return this.sessionNeedsWebAsk(session);
  }

  private activeWebProviders(web: ChatWebEnv | undefined): { search: string; fetch: string } {
    return {
      search: web !== undefined && webSearchReady(web) ? web.searchProvider : 'none',
      fetch: web !== undefined && webFetchReady(web) ? web.fetchProvider : 'none',
    };
  }

  /**
   * The reply to a Chat permission request: `{outcome}`, or the user's answer to a web card ({@link openWebAsk}).
   */
  private chatPermission(req: PermissionRequest): Record<string, unknown> | Promise<unknown> {
    const session = this.sessions.get(req.sessionId);
    const needsWebConsent = session !== undefined && this.requiresWebConsent(session);
    const browserOwner = session?.browser === true && session.turn !== null ? session.turn.turnId : null;
    const decision = decideChatPermission(req, {
      sessionGuarded: session?.guarded === true && session.turn !== null,
      approvals: session?.turn?.approvals ?? 0,
      gmailApprovals: session?.turn?.gmailApprovals ?? 0,
      imessageApprovals: session?.turn?.imessageApprovals ?? 0,
      browserApprovals:
        session === undefined || browserOwner === null ? 0 : (session.browserOwners.get(browserOwner)?.approvals ?? 0),
      browser: session === undefined || browserOwner === null ? null : this.browserFacts(session, browserOwner, 'ask'),
      mailRead: needsWebConsent,
      askBeforeWeb: true,
      web: this.activeWebProviders(session?.web),
    });
    if (decision.kind === 'browser') {
      const turn = session?.turn ?? null;
      // Stop already ended the owner in the broker: a grant or card now would outlive it.
      if (session === undefined || turn === null || turn.cancelled === true || turn.phase === 'cancelling') {
        return PERMISSION_CANCELLED;
      }
      this.browserOwner(session, turn.turnId).approvals += 1;
      return this.browserDecided(session, { kind: 'turn', turn }, req, decision.decision, decision.call);
    }
    if (decision.kind === 'approve') {
      if (session?.turn != null) {
        if (gmailCall(req) !== null) session.turn.gmailApprovals += 1;
        else if (imessageCall(req) !== null) session.turn.imessageApprovals += 1;
        else session.turn.approvals += 1;
        // From the approval on, the result can be in the context: no later web call may carry it out unasked.
        if (mailReadCall(req)) this.markMailRead(session);
        if (imessageReadCall(req)) this.markIMessageRead(session);
      }
      if (session?.ledgerDirty === true) this.saveLedger(session);
      return { outcome: decision.answer };
    }
    if (decision.kind === 'ask' && session?.turn != null) {
      session.turn.approvals += 1;
      return this.openWebAsk(session, { kind: 'turn', turn: session.turn }, req, decision.ask);
    }
    if (decision.kind === 'ask') return PERMISSION_CANCELLED;
    if (session?.turn != null) {
      if (session.turn.recorded === null) session.turn.recorded = decision.cause;
      if (decision.cancelTurn) this.cancelTurnLater(session, decision.cause);
    } else if (decision.cancelTurn) {
      this.cancelStray(req.sessionId);
    }
    return { outcome: decision.answer };
  }

  /** The reply to a permission request of Personal. No card ever opens: the host decides each call at once. */
  private personalPermission(req: PermissionRequest): Record<string, unknown> {
    const session = this.sessions.get(req.sessionId);
    const turn = session?.turn ?? null;
    if (session === undefined || turn === null) {
      this.cancelStray(req.sessionId);
      return PERMISSION_CANCELLED;
    }
    if (turn.cancelled === true || turn.phase === 'cancelling') return PERMISSION_CANCELLED;
    const { run } = session;
    const profile = run === null ? 'personal' : 'personal-run';
    const web = sessionServers(session, this.mode, this.opts.webServer !== undefined).includes(WEB_SERVER_NAME);
    const tools = personalToolKeys(profile, web, accountsOf(session));
    const decision = decidePersonalPermission(req, {
      sessionGuarded: session.guarded,
      tools,
      calls: turn.calls,
      callsMax: run === null ? PERSONAL_CALLS_PER_TURN_MAX : null,
      refusals: turn.refusals,
      refuseWeb: (tool, value) => this.refuseWeb(session, turn, tool, value),
    });
    turn.calls += 1;
    if (decision.kind === 'approve') {
      if (session.ledgerDirty) this.saveLedger(session);
      if (run !== null) run.tap.onStep(calledTool(req, tools));
      return { outcome: decision.answer };
    }
    if (decision.kind === 'note') {
      if (decision.wrong) turn.refusals += 1;
      const answer = noteAnswer(REJECT_ONCE_OPTION_ID, decision.note);
      if (answer !== null) return answer;
    }
    const cause = decision.kind === 'cancel' ? decision.cause : 'tool-refused';
    if (turn.recorded === null) turn.recorded = cause;
    this.cancelTurnLater(session, cause);
    return PERMISSION_CANCELLED;
  }

  /** The check of a web call of Personal: a sentence for the model refuses it. A run has no notes, only its links. */
  private refuseWeb(
    session: HostSession,
    turn: TurnRecord,
    tool: 'web_search' | 'web_fetch',
    value: string,
  ): string | null {
    if (session.run !== null) return tool === 'web_fetch' ? session.links.openInRun(value) : null;
    const listed = tool === 'web_fetch' && session.links.wasSearched(value);
    const why = this.personal?.refuseWeb({ sessionId: session.id, tool, value, listed }) ?? null;
    if (why !== null || tool === 'web_search') return why;
    return session.links.open(value, turn.turnId);
  }

  /** A request of a session with no turn of the host: the agent stops what it does there. */
  private cancelStray(sessionId: string): void {
    const { running } = this;
    if (running === null) return;
    queueMicrotask(() =>
      queueMicrotask(() => {
        try {
          running.process.client.notify('session/cancel', { sessionId });
        } catch {
          // The process is gone.
        }
      }),
    );
  }

  /**
   * A web call of a conversation that read mail opens a card owned by `owner` and waits for the user
   * ({@link answerWeb}). Nothing allows it by default: Stop, the turn's cap, the session going, the process stopping
   * and the agent no longer waiting withdraw it (`cancelled`); no window for {@link denyOpen} denies it with the note.
   * Each call opens its own card.
   */
  private openWebAsk(
    session: HostSession,
    owner: Owner,
    req: PermissionRequest,
    ask: WebAsk,
    callSession = session.id,
  ): Promise<unknown> {
    const readSources = this.sessionWebConsentSources(session);
    const interaction: WebInteraction = {
      ...webInteraction(randomUUID(), req.toolCallId, ask, this.cardNeedles()),
      ...(readSources.length > 0 ? { readSources } : {}),
      openedAt: this.now(),
    };
    this.webAsks.set(interaction, ask);
    return this.openInteraction(session, interaction, PERMISSION_CANCELLED, owner, {
      session: callSession,
      id: req.toolCallId,
    });
  }

  /** The facts a browser call of `owner` is decided on, now. */
  private browserFacts(session: HostSession, owner: string, permission: PermissionMode): BrowserPermissionContext {
    const origin = this.opts.browser?.pageOrigin(session.id) ?? null;
    return {
      mode: this.mode,
      permission,
      mailAsk: this.requiresWebConsent(session),
      origin,
      originChoice: origin === null ? null : (session.browserOwners.get(owner)?.origins.get(origin) ?? null),
      allowsOpen: (url) => session.ledger.allowsBrowserOpen(url),
    };
  }

  /**
   * The agent tab a click, type or press acts on, as the host knows it now (the tab of its newest list); null for any
   * other call.
   */
  private actTab(session: HostSession, call: BrowserCall | null): number | null {
    return call !== null && isBrowserAct(call) ? (this.opts.browser?.refTab(session.id) ?? null) : null;
  }

  /**
   * A click's or type's ref as the newest text of the host's tab that showed it did, now (the tab of {@link actTab});
   * null for any other call, or a ref no text showed.
   */
  private actSeen(session: HostSession, call: BrowserCall | null): RefSeen | null {
    if (call === null || (call.tool !== 'browser_click' && call.tool !== 'browser_type')) return null;
    const ref = this.opts.browser?.describeRef(session.id, call.ref) ?? null;
    return ref === null ? null : { role: ref.role, name: ref.name };
  }

  private browserOwner(session: HostSession, owner: string): BrowserOwnerState {
    let state = session.browserOwners.get(owner);
    if (state === undefined) {
      state = { approvals: 0, origins: new Map(), stopped: false };
      session.browserOwners.set(owner, state);
    }
    return state;
  }

  /**
   * One allowed browser call may run, once, for `owner`: its grant is in the broker before the agent hears the allow,
   * bound to `toolCallId`, the id of the request the allow answers. `tab`: the agent tab a click, type or press acts
   * on; `seen`: a click's or type's ref as the model's list or the user's card showed it. A `helper`'s grant gets no
   * screenshot: the app does not know the helper's model.
   */
  private grantBrowser(
    session: HostSession,
    owner: string,
    toolCallId: string,
    call: BrowserCall | null,
    origin: string | null,
    tab: number | null,
    seen: RefSeen | null,
    helper = false,
    blocked?: string,
  ): void {
    if (call === null || session.browserKey === null) return;
    let budget: string | undefined;
    if (owner.startsWith('helper:')) {
      const entry = session.helperOwners.get(owner.slice('helper:'.length));
      if (entry !== undefined) {
        if (entry.turn !== null && entry.turn === session.turn) budget = entry.turn.turnId;
        else if (entry.wake !== null && entry.wake === session.wake) budget = entry.wake.turnId;
      }
    }
    const grant: BrowserGrant = {
      toolCallId,
      tool: call.tool,
      sig: callSignature(call),
      origin,
      tab,
      seen,
      owner,
      ...(budget === undefined ? {} : { budget }),
      ...(helper ? { helper: true as const } : {}),
      ...(blocked === undefined ? {} : { blocked }),
    };
    this.opts.browser?.grant(session.browserKey, grant);
  }

  /**
   * A browser decision carried out for `owner`: an allow mints the call's grant and answers `allow-once`; a block mints
   * a refusal-only grant so the broker answers `BROWSER_ERROR blocked` without checking the live ledger; a card waits
   * for the user ({@link answerBrowser}); a site the user refused in this turn gets its note and no card. Bypass is
   * decided by {@link workBrowser}.
   */
  private browserDecided(
    session: HostSession,
    owner: Owner,
    req: PermissionRequest,
    decision: BrowserDecision,
    call: BrowserCall | null,
  ): Record<string, unknown> | Promise<unknown> {
    const stopped = this.stoppedBrowser(session, browserOwnerId(owner), req);
    if (stopped !== null) return stopped;
    const canAllow = req.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID && o.kind === 'allow_once');
    const canReject = req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
    if (!canAllow) return PERMISSION_CANCELLED;
    switch (decision.kind) {
      case 'allow':
      case 'bypass':
        this.grantBrowser(
          session,
          browserOwnerId(owner),
          req.toolCallId,
          call,
          decision.origin,
          this.actTab(session, call),
          this.actSeen(session, call),
        );
        return ALLOW_ONCE_ANSWER;
      case 'block':
        this.grantBrowser(
          session,
          browserOwnerId(owner),
          req.toolCallId,
          call,
          null,
          null,
          null,
          false,
          decision.reason,
        );
        return ALLOW_ONCE_ANSWER;
      case 'deny': {
        const answer = canReject ? noteAnswer(REJECT_ONCE_OPTION_ID, decision.note) : null;
        if (answer === null) return PERMISSION_CANCELLED;
        this.opts.listener?.onWebDenied?.(session.id, decision.note);
        return answer;
      }
      case 'card':
        if (!canReject || call === null) return PERMISSION_CANCELLED;
        return this.openBrowserCard(session, owner, req, decision.ask, decision.origin, call);
    }
  }

  /**
   * A browser card owned by `owner`. Nothing allows it by default: Stop, the owner's end, the session going and the
   * agent no longer waiting withdraw it (`cancelled`); no window for {@link denyOpen} denies it with its note. A Chat
   * turn's cap does not run while it is open.
   */
  private openBrowserCard(
    session: HostSession,
    owner: Owner,
    req: PermissionRequest,
    ask: BrowserInteraction['ask'],
    origin: string,
    call: BrowserCall,
  ): Promise<unknown> {
    const needles = this.cardNeedles();
    const ref =
      call.tool === 'browser_click' || call.tool === 'browser_type'
        ? (this.opts.browser?.describeRef(session.id, call.ref) ?? null)
        : null;
    const seen = ref === null ? null : { role: ref.role, name: ref.name };
    const interaction: BrowserInteraction = {
      ...browserInteraction(randomUUID(), req.toolCallId, ask, origin, call, ref, needles),
      openedAt: this.now(),
    };
    this.browserAsks.set(interaction, {
      call,
      owner: browserOwnerId(owner),
      origin,
      tab: this.actTab(session, call),
      seen,
      toolCallId: req.toolCallId,
      req,
    });
    const turn = owner.kind === 'turn' ? owner.turn : null;
    if (turn !== null) this.holdCap(session, turn, true);
    const answered = this.openInteraction(session, interaction, PERMISSION_CANCELLED, owner, {
      session: session.id,
      id: req.toolCallId,
    });
    return turn === null ? answered : answered.finally(() => this.holdCap(session, turn, false));
  }

  /**
   * Work: a browser call, decided in the tick that acts on it under the mode it has then. Bypass writes the history
   * line first; a mode that moved during the write decides again. An input the app cannot read as the agent will is
   * refused: its call could not be signed.
   */
  private async workBrowser(
    proc: AgentProcess,
    session: HostSession,
    owner: Owner,
    req: PermissionRequest,
    browser: BrowserRequest | 'unreadable',
  ): Promise<unknown> {
    if (browser === 'unreadable') {
      const deny = req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
      return deny ? { outcome: { outcome: 'selected', optionId: REJECT_ONCE_OPTION_ID } } : PERMISSION_CANCELLED;
    }
    const id = browserOwnerId(owner);
    for (let round = 0; round < MODE_ROUNDS; round++) {
      if (!this.asks(proc, session, owner)) return PERMISSION_CANCELLED;
      const stopped = this.stoppedBrowser(session, id, req);
      if (stopped !== null) return stopped;
      const decision = decideBrowserPermission(browser.call, this.browserFacts(session, id, this.modeOf(session.id)));
      if (decision.kind !== 'bypass' || browser.call === null) {
        return this.browserDecided(session, owner, req, decision, browser.call);
      }
      const answer = await this.browserAllowAll(proc, session, owner, req, browser.call);
      if (answer !== MOVED) return answer;
    }
    if (!this.asks(proc, session, owner)) return PERMISSION_CANCELLED;
    const decision = decideBrowserPermission(browser.call, this.browserFacts(session, id, 'ask'));
    return this.browserDecided(session, owner, req, decision, browser.call);
  }

  /**
   * Work Bypass: an act is allowed after its history line, as {@link allowAll} allows any request. The decision is made
   * again after the write: a Stop of the owner meanwhile withdraws the line and answers the stop note; anything but
   * Bypass then (the mode moved, a mail read) ends the round `moved` and withdraws the line.
   */
  private async browserAllowAll(
    proc: AgentProcess,
    session: HostSession,
    owner: Owner,
    req: PermissionRequest,
    call: BrowserCall,
  ): Promise<unknown> {
    const mark = this.browserAllowAllMark(proc, session, owner, req);
    const written = await this.writeLine(session, mark);
    if (!this.asks(proc, session, owner)) {
      if (written) this.withdraw(session, mark);
      return PERMISSION_CANCELLED;
    }
    const id = browserOwnerId(owner);
    const stopped = this.stoppedBrowser(session, id, req);
    if (stopped !== null) {
      if (written) this.withdraw(session, mark);
      return stopped;
    }
    const now = decideBrowserPermission(call, this.browserFacts(session, id, this.modeOf(session.id)));
    if (!written || now.kind !== 'bypass') {
      if (written) this.withdraw(session, mark);
      return MOVED;
    }
    this.grantBrowser(
      session,
      id,
      req.toolCallId,
      call,
      now.origin,
      this.actTab(session, call),
      this.actSeen(session, call),
    );
    this.opts.listener?.onModeMarked?.(session.id, mark);
    return ALLOW_ONCE_ANSWER;
  }

  /** The Bypass history line of the session's own browser request. */
  private browserAllowAllMark(
    proc: AgentProcess,
    session: HostSession,
    owner: Owner,
    req: PermissionRequest,
  ): AllowedMark {
    const ask: Ask = {
      proc,
      session,
      owner,
      req,
      place: { cwd: session.cwd, home: this.opts.homeDir ?? homedir() },
      callSession: session.id,
      elsewhere: false,
    };
    const shown = showableWhole(req) ? { ...this.card(ask, null), options: [] } : null;
    return {
      kind: 'allowed',
      at: this.now(),
      mode: 'bypass',
      toolCallId: req.toolCallId,
      access: accessOf(req),
      card: shown,
    };
  }

  /**
   * Work: the request is decided by the conversation's permission mode ({@link openWorkCard}) for its owner: a helper
   * of a live run asks for the run, else the typed turn owns it, else the wake turn. A request with no live owner, or
   * from a process that is gone, is answered `cancelled`.
   */
  private workPermission(proc: AgentProcess, req: PermissionRequest): Promise<unknown> {
    const session = this.sessions.get(req.sessionId);
    const owner = session === undefined ? null : ownerOf(session, req);
    if (session === undefined || owner === null || !this.asks(proc, session, owner)) {
      return Promise.resolve(PERMISSION_CANCELLED);
    }
    const gmail = workGmailAnswer(req, session.gmail);
    if (gmail !== null) {
      if (mailReadCall(req) && !this.markMailRead(session)) {
        return Promise.resolve(PERMISSION_CANCELLED);
      }
      return Promise.resolve({ outcome: gmail });
    }
    const imessage = workIMessageAnswer(req, session.imessage);
    if (imessage !== null) {
      if (imessageReadCall(req) && !this.markIMessageRead(session)) {
        return Promise.resolve(PERMISSION_CANCELLED);
      }
      return Promise.resolve({ outcome: imessage });
    }
    const browser = session.browser ? browserRequest(req) : null;
    // A helper's request does not say which server it is for, and a helper's own agent file may bring a server of this
    // name: only the session's own requests get the browser policy, and only those the guard alone asked for. Any
    // other hook that asked gets the ordinary card.
    if (browser !== null && req.requester === null) {
      if (browser === 'unreadable' || onlyGuardAsked(req, this.running?.browserGuardHook ?? null)) {
        return this.workBrowser(proc, session, owner, req, browser);
      }
      const stopped = this.stoppedBrowser(session, browserOwnerId(owner), req);
      if (stopped !== null) return Promise.resolve(stopped);
      const refused = this.refusedSite(session, browserOwnerId(owner), req, browser.call);
      if (refused !== null) return Promise.resolve(refused);
    }
    const logins = workLoginsAnswer(req, session.logins);
    if (logins !== null) return Promise.resolve({ outcome: logins });
    const needsWebConsent = this.requiresWebConsent(session);
    const webDecision = decideWorkWebPermission(req, {
      sessionHasWeb: this.hasWorkWeb(session),
      mailRead: needsWebConsent,
      askBeforeWeb: true,
      web: this.activeWebProviders(session.web),
    });
    if (webDecision !== null) {
      if (webDecision.kind === 'approve') {
        if (session.ledgerDirty) this.saveLedger(session);
        if (session.gateFile !== null && !existsSync(session.gateFile)) this.writeGate(session);
        return Promise.resolve({ outcome: webDecision.answer });
      }
      if (webDecision.kind === 'ask') {
        return this.openWebAsk(session, owner, req, webDecision.ask, req.requester?.sessionId ?? session.id);
      }
      return Promise.resolve({ outcome: webDecision.answer });
    }
    const requester = req.requester;
    const elsewhere = requester !== null && folderKey(requester.cwd) !== folderKey(session.cwd);
    // A helper in another folder names its paths from there.
    const place = { cwd: elsewhere ? requester.cwd : session.cwd, home: this.opts.homeDir ?? homedir() };
    const helperBrowser = browser === null || browser === 'unreadable' ? null : browser.call;
    const origin =
      helperBrowser !== null && isBrowserAct(helperBrowser)
        ? (this.opts.browser?.pageOrigin(session.id) ?? null)
        : null;
    const tab = this.actTab(session, helperBrowser);
    const seenRef = this.actSeen(session, helperBrowser);
    const ask: Ask = {
      proc,
      session,
      owner,
      req,
      place,
      callSession: requester?.sessionId ?? session.id,
      elsewhere,
      ...(this.isHelperWebRequest(session, req) ? { helperWeb: true as const } : {}),
      ...(browser === null ? {} : { helperBrowser }),
      ...(origin === null ? {} : { browserTab: tab }),
    };
    const seen: Seen = { work: this.folderCalls(session.cwd).gen, temps: new Map() };
    for (const top of tempRoots(this.gatePlace(place)).map((r) => r.top)) {
      seen.temps.set(top, this.folderCalls(top).gen);
    }
    const key = callKey(ask.callSession, req.toolCallId);
    const call = { gone: false };
    this.deciding.set(key, call);
    const { path } = requestTarget(req);
    const launch = readPdfLaunch(req);
    const pdfFacts = this.opts.pdfFacts;
    const decide = (): Promise<unknown> =>
      launch !== null && pdfFacts !== undefined
        ? pdfFacts(session.id, launch.pdf).then(
            (facts) => this.openWorkCard({ ...ask, pdf: facts }, null, seen),
            () => this.openWorkCard(ask, null, seen),
          )
        : path === null
          ? this.openWorkCard(ask, null, seen)
          : editLanding(agentPath(path, place)).then(
              (landing) => this.openWorkCard(ask, landing, seen),
              () => this.openWorkCard(ask, null, seen),
            );
    const never = this.opts.never;
    const shell = shellCommand(req);
    const decided =
      never === undefined || shell === null
        ? decide()
        : never
            .ready()
            .then(() => this.ruleFirst(ask, never, shell.text))
            .then((ruled) => (ruled === null ? decide() : ruled));
    return decided
      .then((answer) => {
        // The grant is in the broker before the agent hears the allow, for when the call reaches the app's server.
        if (helperBrowser !== null && allowsOnce(answer))
          this.grantBrowser(
            session,
            browserOwnerId(owner),
            req.toolCallId,
            helperBrowser,
            origin,
            tab,
            seenRef,
            requester !== null,
          );
        return answer;
      })
      .finally(() => {
        if (this.deciding.get(key) === call) this.deciding.delete(key);
      });
  }

  /**
   * Work, before the mode is read: a shell command (a command or a monitor) a never-allow rule of the Work folder
   * matches gets no card in any mode. It is denied with the rule's note, so the agent goes on; past
   * {@link NEVER_PER_TURN_MAX} hits of its owner the deny is plain and a typed turn ends `never-loop`. A command the app
   * cannot read (`command` null: not text), in a folder with rules, is marked so that Bypass asks. Null: the mode decides.
   */
  private ruleFirst(ask: Ask, never: NeverRules, command: string | null): unknown {
    const { proc, session, owner, req } = ask;
    if (!this.asks(proc, session, owner)) return PERMISSION_CANCELLED;
    const rules = never.rulesOf(session.cwd);
    const found = command !== null ? neverMatch(command, rules) : rules.length === 0 ? null : 'unread';
    if (found === null) return null;
    if (found === 'unread') {
      ask.neverUnread = true;
      return null;
    }
    const record =
      owner.kind === 'turn'
        ? owner.turn
        : owner.kind === 'wake'
          ? owner.wake
          : owner.kind === 'run'
            ? session.runs.get(owner.runId)
            : session.helperOwners.get(owner.childId);
    const hits = record === undefined ? 1 : (this.neverHits.get(record) ?? 0) + 1;
    if (record !== undefined) this.neverHits.set(record, hits);
    const words = ruleText(found.words);
    const deny = req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
    const noted = deny && hits <= NEVER_PER_TURN_MAX ? noteAnswer(REJECT_ONCE_OPTION_ID, neverNote(words)) : null;
    if (noted === null) this.recordDenied(session, owner, deny ? 'never-loop' : 'denied');
    const shown = showableWhole(req) ? { ...this.card(ask, null), options: [] } : null;
    this.opts.listener?.onRuleDenied?.(session.id, {
      toolCallId: req.toolCallId,
      access: accessOf(req),
      card: shown,
      ...childOf(session, ask.callSession),
      ruleId: found.id,
      words,
      noted: noted !== null,
    });
    if (noted !== null) return noted;
    return deny ? { outcome: { outcome: 'selected', optionId: REJECT_ONCE_OPTION_ID } } : PERMISSION_CANCELLED;
  }

  /**
   * A card opens only for a live owner of the process that asked: the typed turn while it runs (not stopped), a run
   * while it is `active` and not stopping, the wake turn while it runs. Anything else is answered `cancelled`.
   */
  private asks(proc: AgentProcess, session: HostSession, owner: Owner): boolean {
    if (!session.guarded || this.sessions.get(session.id) !== session || this.running?.process !== proc) return false;
    switch (owner.kind) {
      case 'turn':
        return session.turn === owner.turn && owner.turn.phase !== 'cancelling' && owner.turn.recorded === null;
      case 'run': {
        const run = session.runs.get(owner.runId);
        return run !== undefined && !run.stopping;
      }
      case 'wake':
        return session.wake === owner.wake && owner.wake.phase === 'running';
      case 'helper': {
        const helper = session.tracker.agent(owner.childId);
        const entry = session.helperOwners.get(owner.childId);
        return (
          session.op === null &&
          helper !== null &&
          helper.childId === owner.childId &&
          helper.run === null &&
          !helper.stopping &&
          entry?.cancelled !== true &&
          (entry?.turn === null || entry?.turn === undefined || (!entry.turn.cancelled && entry.turn.recorded === null))
        );
      }
    }
  }

  /** The permission mode of a session now; Ask when the host has no mode source. */
  private modeOf(sessionId: string): PermissionMode {
    const mode = this.opts.permission?.modeOf(sessionId);
    return mode === 'auto' || mode === 'bypass' ? mode : 'ask';
  }

  /**
   * The round loop. Each round reads the mode in the tick that acts on it: Ask opens the card, Auto runs the gate,
   * Bypass allows. A round whose mode moved during a wait (disk facts, history line) ends `moved`, and the next round
   * decides under the new mode, so a request never opens a card or gets an allow under a mode that is gone.
   */
  private async openWorkCard(ask: Ask, landing: string | null, seen: Seen): Promise<unknown> {
    const { proc, session, owner, req } = ask;
    for (let round = 0; round < MODE_ROUNDS; round++) {
      if (!this.asks(proc, session, owner)) return PERMISSION_CANCELLED;
      const mode = this.modeOf(session.id);
      if (mode !== 'ask' && !offersOnce(req)) {
        this.recordDenied(session, owner);
        return PERMISSION_CANCELLED;
      }
      if (mailBound(ask) && this.requiresWebConsent(session)) {
        if (!showableWhole(req)) return this.tooLong(ask);
        return this.workCard(ask, this.card(ask, landing));
      }
      if (mode === 'bypass') {
        if (ask.neverUnread === true) {
          if (!showableWhole(req)) return this.tooLong(ask);
          return this.workCard(ask, { ...this.card(ask, landing), neverUnread: true });
        }
        const answer = await this.allowAll(ask, landing);
        if (answer !== MOVED) return answer;
        continue;
      }
      if (!showableWhole(req)) return this.tooLong(ask);
      const interaction = this.card(ask, landing);
      if (mode === 'ask') return this.workCard(ask, interaction);
      const answer = await this.autoAnswer(ask, landing, seen, interaction);
      if (answer !== MOVED) return answer;
    }
    if (!this.asks(proc, session, owner)) return PERMISSION_CANCELLED;
    if (!showableWhole(req)) return this.tooLong(ask);
    return this.workCard(ask, this.card(ask, landing));
  }

  /** The card a request would open: who asks (a helper, its run, its folder when not the Work folder) included. */
  private card(ask: Ask, landing: string | null): PermissionInteraction {
    const { req, session } = ask;
    const requester = req.requester;
    const from =
      requester === null
        ? undefined
        : {
            label: requester.label,
            run: requester.runId === null ? null : (session.runs.get(requester.runId)?.name ?? null),
            cwd: ask.elsewhere ? requester.cwd : null,
            child: requester.sessionId,
          };
    const card: PermissionInteraction = {
      ...workInteraction(randomUUID(), req, this.cardNeedles(), ask.place, landing, from),
      openedAt: this.now(),
    };
    if (ask.helperBrowser !== undefined) {
      card.options = card.options.filter((o) => o.optionId !== ALWAYS_ALLOW_OPTION_ID);
      if (mailBound(ask)) this.helperBrowserMailCards.add(card);
      if (ask.browserTab !== undefined) this.browserActCards.set(card, ask.browserTab);
    }
    // A sign-in, Gmail or iMessage call is never allowed for good: each fill uses Portato's own card, and a helper's
    // shadowed or hook-guarded Gmail/iMessage call must not write a persistent MCP grant.
    if (
      ask.helperWeb === true ||
      loginsCall(req) !== null ||
      (session.gmail && gmailCall(req) !== null) ||
      (session.imessage && imessageCall(req) !== null)
    ) {
      card.options = card.options.filter((o) => o.optionId !== ALWAYS_ALLOW_OPTION_ID);
    }
    if (session.gmail && mailReadCall(req)) {
      this.gmailReadCards.add(card);
    }
    if (session.imessage && imessageReadCall(req)) {
      this.imessageReadCards.add(card);
    }
    if (ask.helperWeb === true) {
      const call = webCall(req);
      this.helperWebCalls.set(
        card,
        call !== null && call.input.kind === 'object'
          ? { tool: call.toolName === 'mlx_web__web_fetch' ? 'web_fetch' : 'web_search', input: call.input.value }
          : null,
      );
    }
    const pdf = pdfLaunchRow(req, ask.pdf ?? null);
    if (pdf !== null) card.pdfRead = { ...pdf, name: shownCut(pdf.name, CARD_NAME_MAX, this.cardNeedles()) };
    const command = requestTarget(req).command;
    const deny = card.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
    const offered =
      this.opts.never === undefined || command === null || !deny ? null : neverOffer(command, this.cardNeedles());
    if (offered === null) return card;
    card.never = { short: ruleText(offered.short), exact: ruleText(offered.exact) };
    this.neverOffers.set(card, offered);
    return card;
  }

  /** A command or path too long to show whole is denied without asking: the card must show exactly what would run. */
  private tooLong(ask: Ask): unknown {
    this.recordDenied(ask.session, ask.owner);
    const deny = ask.req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once');
    return deny ? { outcome: { outcome: 'selected', optionId: REJECT_ONCE_OPTION_ID } } : PERMISSION_CANCELLED;
  }

  /** The card, opened in this tick; the user's answer settles it. */
  private workCard(ask: Ask, interaction: PermissionInteraction): Promise<unknown> {
    if (this.deciding.get(callKey(ask.callSession, ask.req.toolCallId))?.gone === true) {
      return Promise.resolve(PERMISSION_CANCELLED);
    }
    const own = ownBrowserOwner(ask);
    if (own !== null) {
      const stopped = this.stoppedBrowser(ask.session, own, ask.req);
      if (stopped !== null) return Promise.resolve(stopped);
      this.ownBrowserCards.set(interaction, own);
    }
    return this.openInteraction(
      ask.session,
      interaction,
      PERMISSION_CANCELLED,
      ask.owner,
      { session: ask.callSession, id: ask.req.toolCallId },
      staysBehind(ask.req),
    );
  }

  /**
   * Bypass: `allow-once` for any request, after its history line. No gate, no count, no folder limit, no window
   * check. With no `allow-once` offered the card opens. The mode is read again after the line: a move away ends the
   * round `moved`, and a line that was written then is withdrawn.
   */
  private async allowAll(ask: Ask, landing: string | null): Promise<unknown> {
    const { proc, session, owner, req } = ask;
    if (!req.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID && o.kind === 'allow_once')) {
      if (!showableWhole(req)) return this.tooLong(ask);
      return this.workCard(ask, this.card(ask, landing));
    }
    const shown = showableWhole(req) ? { ...this.card(ask, landing), options: [] } : null;
    const mark: AllowedMark = {
      kind: 'allowed',
      at: this.now(),
      mode: 'bypass',
      toolCallId: req.toolCallId,
      access: accessOf(req),
      card: shown,
      ...childOf(session, ask.callSession),
    };
    const written = await this.writeLine(session, mark);
    if (!this.asks(proc, session, owner)) {
      if (written) this.withdraw(session, mark);
      return PERMISSION_CANCELLED;
    }
    const own = ownBrowserOwner(ask);
    const stopped = own === null ? null : this.stoppedBrowser(session, own, req);
    if (stopped !== null) {
      if (written) this.withdraw(session, mark);
      return stopped;
    }
    if (!written || this.modeOf(session.id) !== 'bypass' || (mailBound(ask) && this.requiresWebConsent(session))) {
      if (written) this.withdraw(session, mark);
      return MOVED;
    }
    if (session.gmail && mailReadCall(req) && !this.markMailRead(session)) {
      if (written) this.withdraw(session, mark);
      return PERMISSION_CANCELLED;
    }
    if (session.imessage && imessageReadCall(req) && !this.markIMessageRead(session)) {
      if (written) this.withdraw(session, mark);
      return PERMISSION_CANCELLED;
    }
    this.callStarted(session, ask.callSession, req.toolCallId, {
      changes: true,
      wide: true,
      ...(staysBehind(req) ? { stays: true as const } : {}),
    });
    if (ask.helperWeb === true) {
      if (session.ledgerDirty) this.saveLedger(session);
      if (session.gateFile !== null && !existsSync(session.gateFile)) this.writeGate(session);
    }
    this.opts.listener?.onModeMarked?.(session.id, mark);
    return ALLOW_ONCE_ANSWER;
  }

  /** The history line of an allowed call; false when it was not written. */
  private async writeLine(session: HostSession, mark: AllowedMark): Promise<boolean> {
    try {
      return (await this.opts.listener?.onModeAllowed?.(session.id, mark)) === true;
    } catch {
      return false;
    }
  }

  private withdraw(session: HostSession, mark: AllowedMark): void {
    this.opts.listener?.onModeWithdrawn?.(session.id, mark);
  }

  private folderCalls(cwd: string): FolderCalls {
    const key = folderKey(cwd);
    let folder = this.folders.get(key);
    if (folder === undefined) {
      folder = { gen: 0, busy: new Map() };
      this.folders.set(key, folder);
    }
    return folder;
  }

  /**
   * Raises `gen` of the session's folder, of every folder a change there can reach (all of them for a wide one), and of
   * every folder that holds or lies in a temp root the call reaches.
   */
  private raise(session: HostSession, wide: boolean, reach: readonly string[] = []): void {
    const own = folderKey(session.cwd);
    this.folderCalls(session.cwd);
    const temps = reach.map((top) => folderKey(top));
    for (const [key, folder] of this.folders) {
      if (wide || nestedFolders(key, own) || temps.some((t) => nestedFolders(key, t))) folder.gen += 1;
    }
  }

  /**
   * A call of the session's folder (and of each temp root it reaches) starts running; one that may change it raises
   * `gen`. `callSession` is the session that runs it: a helper's own id for a helper's call.
   */
  private callStarted(session: HostSession, callSession: string, toolCallId: string, call: FolderCall): void {
    const id = callKey(callSession, toolCallId);
    this.folderCalls(session.cwd).busy.set(id, call);
    for (const top of call.reach ?? []) this.folderCalls(top).busy.set(id, call);
    if (call.changes) this.raise(session, call.wide, call.reach);
  }

  /**
   * A call leaves the folder (it ended, or its allow was given back). `gen` goes up when it could change the folder,
   * and for an unknown call of a session the agent may run calls for without asking.
   */
  private callEnded(session: HostSession, callSession: string, toolCallId: string): void {
    const folder = this.folderCalls(session.cwd);
    const key = callKey(callSession, toolCallId);
    const call = folder.busy.get(key);
    if (call?.stays === true) {
      this.raise(session, call.wide, call.reach);
      return;
    }
    folder.busy.delete(key);
    for (const top of call?.reach ?? []) this.folderCalls(top).busy.delete(key);
    if (call?.changes === true) this.raise(session, call.wide, call.reach);
    else if (call === undefined && session.granted) this.raise(session, true);
  }

  /**
   * Another call runs that this one could race: in this folder, a folder that holds it or one it holds, either may
   * change the folder; anywhere else, the other may change any folder.
   */
  private folderBusy(
    session: HostSession,
    callSession: string,
    toolCallId: string,
    changes: boolean,
    reach: readonly string[],
  ): boolean {
    const own = callKey(callSession, toolCallId);
    const place = folderKey(session.cwd);
    const temps = reach.map((top) => folderKey(top));
    for (const [key, folder] of this.folders) {
      const near = nestedFolders(key, place) || temps.some((t) => nestedFolders(key, t));
      for (const [id, other] of folder.busy) {
        if (id === own) continue;
        if (other.wide || (near && (other.changes || changes))) return true;
      }
    }
    return false;
  }

  /** The place the Auto gate judges: the Work folder, the temp roots and whose files are yours. */
  private gatePlace(place: WorkPlace): WorkPlace {
    return {
      ...place,
      temp: this.opts.tempRoots ?? [],
      uid: this.opts.uid ?? process.getuid?.() ?? -1,
      login: this.opts.login ?? processLogin(),
      refused: this.opts.refused ?? [],
    };
  }

  /**
   * Work: an ended call leaves its folder. In a session with an "always" grant the agent runs calls with no request,
   * so a new call that is not a read joins the folder as one that may change it. `callSession` is the session whose
   * line this is: the session itself, or a helper of it.
   */
  private trackCall(session: HostSession, update: Record<string, unknown>, callSession: string): void {
    const ended = endedCall(update);
    if (ended !== null) {
      this.callEnded(session, callSession, ended);
      return;
    }
    if (!session.granted || update.sessionUpdate !== 'tool_call' || typeof update.toolCallId !== 'string') return;
    const kind = update.kind;
    if (kind === 'read' || kind === 'search' || kind === 'think' || kind === 'fetch') return;
    if (!this.folderCalls(session.cwd).busy.has(callKey(callSession, update.toolCallId))) {
      this.callStarted(session, callSession, update.toolCallId, { changes: true, wide: true });
    }
  }

  /**
   * Auto: the app's own `allow-once` when every rule of the gate passes and the history line is written; else the
   * card with the reason, opened in the tick of the last mode check. `MOVED` when the mode is no longer Auto at a
   * check. A call is counted in the same tick as its decision, so requests that arrive together cannot pass the cap;
   * a call that does not get its allow gives the count back. Any error asks.
   */
  private async autoAnswer(
    ask: Ask,
    landing: string | null,
    seen: Seen,
    interaction: PermissionInteraction,
  ): Promise<unknown> {
    const { proc, session, owner, req, place, callSession } = ask;
    let count = this.countOf(session, owner);
    if (count === null) return PERMISSION_CANCELLED;
    let decision: AutoDecision;
    let changes = true;
    let stale = false;
    let facts: AutoFacts | null = null;
    const gate = this.gatePlace(place);
    const folder = this.folderCalls(session.cwd);
    const watched = (): boolean => this.opts.permission?.watched() === true;
    /** The gens of the Work folder and of each temp root the call reaches, as they are now. */
    const gens = (reach: readonly string[]): number[] => [folder.gen, ...reach.map((top) => this.folderCalls(top).gen)];
    const moved = (reach: readonly string[]): boolean =>
      folder.gen !== seen.work || reach.some((top) => this.folderCalls(top).gen !== (seen.temps.get(top) ?? -1));
    try {
      facts = await autoFacts(req, gate, landing, { cdpath: this.cdpath() });
      if (!this.asks(proc, session, owner)) return PERMISSION_CANCELLED;
      if (moved(facts.reach)) {
        // A call that may change the folder started or ended while the facts were read: read them once more.
        const again = gens(facts.reach);
        const path = requestTarget(req).path;
        if (path !== null && (await editLanding(agentPath(path, place)).catch(() => null)) !== landing) stale = true;
        const reach = facts.reach;
        facts = await autoFacts(req, gate, landing, { cdpath: this.cdpath() });
        if (!this.asks(proc, session, owner)) return PERMISSION_CANCELLED;
        if (facts.reach.some((top) => !reach.includes(top))) stale = true;
        else if (gens(reach).some((gen, k) => gen !== again[k])) stale = true;
      }
      const liveCount = this.countOf(session, owner);
      if (liveCount === null) return PERMISSION_CANCELLED;
      count = liveCount;
      changes = changesFolder(facts, interaction.access);
      decision = decideAuto({
        auto: this.modeOf(session.id) === 'auto',
        watched: watched(),
        request: req,
        interaction,
        guardHook: this.running?.guardHook ?? null,
        browserGuardHook: this.running?.browserGuardHook ?? null,
        elsewhere: ask.elsewhere,
        facts,
        allowed: count.approvals,
        pdf: ask.pdf ?? null,
        pdfBusy:
          ask.pdf !== undefined &&
          this.runs(session.id).some((r) => r.name === READ_PDF_WORKFLOW && (r.live || r.waiting)),
      });
    } catch {
      decision = { allow: false, why: 'unread' };
    }
    const asking = (why: AutoAsk, found?: AutoAskDetail): Promise<unknown> => {
      interaction.autoAsk = why;
      if (found !== undefined) {
        interaction.autoAskDetail = {
          part: shownCut(found.part, AUTO_PART_MAX, this.cardNeedles()),
          more: found.more,
          cause: found.cause,
        };
      }
      return this.workCard(ask, interaction);
    };
    if (this.modeOf(session.id) !== 'auto') return MOVED;
    if (!decision.allow) return asking(decision.why ?? 'unread', decision.detail);
    const launch = decision.pdf === true;
    if (!launch && interaction.access !== 'bash' && interaction.access !== 'edit') return asking('not-covered');
    const reach = launch ? [] : (facts?.reach ?? tempRoots(gate).map((r) => r.top));
    if (!launch) {
      if (stale || this.folderBusy(session, callSession, req.toolCallId, changes, reach)) {
        return asking('unknown-target');
      }
      this.callStarted(session, callSession, req.toolCallId, {
        changes,
        wide: false,
        ...(reach.length > 0 ? { reach } : {}),
      });
    }
    const mine = gens(reach);
    const epoch = count.approvalEpoch;
    count.approvals += 1;
    const giveBack = (): void => {
      if (count.approvalEpoch === epoch && count.approvals > 0) count.approvals -= 1;
      if (!launch) this.callEnded(session, callSession, req.toolCallId);
    };
    const mark: AllowedMark = {
      kind: 'allowed',
      at: this.now(),
      mode: 'auto',
      toolCallId: req.toolCallId,
      access: interaction.access,
      card: { ...interaction, options: [] },
      ...(facts?.touched === true ? { temp: true as const } : {}),
      ...childOf(session, callSession),
    };
    const written = await this.writeLine(session, mark);
    if (!this.asks(proc, session, owner)) {
      giveBack();
      if (written) this.withdraw(session, mark);
      return PERMISSION_CANCELLED;
    }
    if (!written || this.modeOf(session.id) !== 'auto') {
      giveBack();
      if (written) this.withdraw(session, mark);
      return MOVED;
    }
    if (!watched()) {
      giveBack();
      this.withdraw(session, mark);
      return asking('no-window');
    }
    if (!launch && gens(reach).some((gen, k) => gen !== mine[k])) {
      giveBack();
      this.withdraw(session, mark);
      return asking('unknown-target');
    }
    this.opts.listener?.onModeMarked?.(session.id, mark);
    return ALLOW_ONCE_ANSWER;
  }

  /** The Work environment sets `CDPATH`. */
  private cdpath(): boolean {
    const value = (this.opts.baseEnv ?? process.env).CDPATH;
    return value !== undefined && value !== '';
  }

  /** Work: `_x.ai/exit_plan_mode` becomes a plan card; anything that cannot be shown is answered `cancelled`. */
  private workPlan(proc: AgentProcess, params: unknown): Promise<unknown> {
    const req = readPlanRequest(params);
    const session = req === null ? undefined : this.sessions.get(req.sessionId);
    const turn = session?.turn ?? null;
    if (req === null || session === undefined || turn === null) return Promise.resolve(PLAN_CANCELLED);
    const owner: Owner = { kind: 'turn', turn };
    if (!this.asks(proc, session, owner)) return Promise.resolve(PLAN_CANCELLED);
    const interaction = { ...planInteraction(randomUUID(), req, this.cardNeedles()), openedAt: this.now() };
    return this.openInteraction(session, interaction, PLAN_CANCELLED, owner, {
      session: session.id,
      id: req.toolCallId,
    });
  }

  /**
   * Work: `_x.ai/ask_user_question` becomes a question card for the typed turn, else the wake turn, in every permission
   * mode. "No answer" (`cancelled`) and no card: a request that cannot be read, one over the card's limits (with a
   * conversation notice), one past {@link ASKS_PER_TURN_MAX} calls of its turn, or one with no live owner. The agent
   * asks one question call at a time, so an older open card of the session is one it stopped waiting on.
   */
  private workQuestion(proc: AgentProcess, params: unknown): Promise<unknown> {
    const read = readQuestionRequest(params);
    const session =
      read === null ? undefined : this.sessions.get(read.kind === 'ok' ? read.req.sessionId : read.sessionId);
    if (read === null || session === undefined) return Promise.resolve(QUESTION_CANCELLED);
    const owner: Extract<Owner, { kind: 'turn' | 'wake' }> | null =
      session.turn !== null
        ? { kind: 'turn', turn: session.turn }
        : session.wake !== null
          ? { kind: 'wake', wake: session.wake }
          : null;
    if (owner === null || !this.asks(proc, session, owner)) return Promise.resolve(QUESTION_CANCELLED);
    if (read.kind === 'too-long') {
      this.opts.listener?.onNotice?.(session.id, { code: 'question-too-long', tone: 'warning' });
      return Promise.resolve(QUESTION_CANCELLED);
    }
    const record = owner.kind === 'turn' ? owner.turn : owner.wake;
    const calls = (this.questionCalls.get(record) ?? 0) + 1;
    this.questionCalls.set(record, calls);
    if (calls > ASKS_PER_TURN_MAX) return Promise.resolve(QUESTION_CANCELLED);
    for (const [id, open] of session.interactions) {
      if (open.interaction.kind === 'question') this.settleInteraction(session, id, open.withdrawn, 'expired');
    }
    const interaction = questionInteraction(randomUUID(), read.req, this.cardNeedles(), this.now());
    this.questionRequests.set(interaction, read.req);
    return this.openInteraction(session, interaction, QUESTION_CANCELLED, owner, {
      session: session.id,
      id: read.req.toolCallId,
    });
  }

  /**
   * Work: `_x.ai/mcp/elicit` becomes an MCP card in every permission mode, owned by the typed turn, else the wake
   * turn, else a live run (the request names no helper); with none it is answered `cancel`. A form the app cannot draw,
   * or a link that is not a safe web address, still opens a card, with Decline only.
   */
  private workElicit(proc: AgentProcess, params: unknown): Promise<unknown> {
    const req = readElicitRequest(params);
    const session = req === null ? undefined : this.sessions.get(req.sessionId);
    if (req === null || session === undefined) return Promise.resolve(MCP_CANCEL);
    const run = [...session.runs].find(([, r]) => !r.stopping)?.[0];
    const owner: Owner | null =
      session.turn !== null
        ? { kind: 'turn', turn: session.turn }
        : session.wake !== null
          ? { kind: 'wake', wake: session.wake }
          : run !== undefined
            ? { kind: 'run', runId: run }
            : null;
    if (owner === null || !this.asks(proc, session, owner)) return Promise.resolve(MCP_CANCEL);
    let interaction: McpInteraction;
    if (req.mode === 'url') {
      interaction = linkInteraction(randomUUID(), req, this.cardNeedles(), this.now());
      this.mcpForms.set(interaction, { server: req.server, specs: null, elicitationId: req.elicitationId });
    } else {
      const specs = req.schema === undefined ? [] : parseForm(req.schema);
      interaction = mcpInteraction(randomUUID(), req, specs, this.cardNeedles(), this.now());
      this.mcpForms.set(interaction, { server: req.server, specs, elicitationId: null });
    }
    if (owner.kind === 'run') interaction.run = session.runs.get(owner.runId)?.name ?? owner.runId;
    return this.openInteraction(session, interaction, MCP_CANCEL, owner, { session: session.id, id: req.toolCallId });
  }

  /** Every needle is known before a card text is cut: a key cut in two would no longer match. */
  private cardNeedles(): string[] {
    return needleList((this.opts.needles ?? (() => this.opts.providers.secretNeedles()))());
  }

  /** `call`: the session whose call asks (a helper's, or the session's own) and the agent's tool call id. */
  private openInteraction(
    session: HostSession,
    interaction: Interaction,
    withdrawn: unknown,
    owner: Owner,
    call: { session: string; id: string },
    stays = false,
  ): Promise<unknown> {
    return new Promise<unknown>((resolve) => {
      session.interactions.set(interaction.id, {
        interaction,
        settle: resolve,
        withdrawn,
        owner,
        callSession: call.session,
        callId: call.id,
        stays,
      });
      this.opts.listener?.onInteraction?.(session.id, interaction);
      this.emitState();
    });
  }

  /**
   * The agent stopped waiting on a request it sent from `callSession` (a helper's session for a helper's ask): every
   * open card of that call closes as `expired`, and the request gets the answer that withdraws it. A request still
   * being decided opens no card. A call answered here already changes nothing.
   */
  private expireAsk(callSession: string, toolCallId: string): void {
    const call = this.deciding.get(callKey(callSession, toolCallId));
    if (call !== undefined) call.gone = true;
    for (const session of this.sessions.values()) {
      const gone = [...session.interactions].filter(
        ([, open]) => open.callSession === callSession && open.callId === toolCallId,
      );
      for (const [id, open] of gone) this.settleInteraction(session, id, open.withdrawn, 'expired');
    }
  }

  // ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────────

  private call(running: Running, method: string, params: unknown, timeoutMs: number): Promise<unknown> {
    return this.replyOf(running, running.process.client.request(method, params, timeoutMs));
  }

  /** A soft load's {@link call}: a miss of `ms` is `load-slow` and leaves the agent alive (the late reply is dropped). */
  private async softLoadCall(running: Running, method: string, params: unknown, ms: number): Promise<unknown> {
    try {
      return await running.process.client.requestSoft(method, params, ms);
    } catch (error) {
      if (!(error instanceof AcpSoftTimeoutError)) return this.replyOf(running, Promise.reject(error));
      error.late.catch(() => {});
      throw new AgentHostError('load-slow');
    }
  }

  /** A reply, or the error the host throws for it: an error reply as it came, else a protocol error or a crash. */
  private async replyOf(running: Running, reply: Promise<unknown>): Promise<unknown> {
    try {
      return await reply;
    } catch (error) {
      if (error instanceof AcpRpcError) throw error;
      const broke = running.process.brokeProtocol || running.process.running;
      throw new AgentHostError(broke ? 'agent-protocol-error' : 'agent-crashed');
    }
  }

  private emitTurn(session: HostSession): void {
    this.opts.listener?.onTurn?.(session.id, shownTurn(session));
  }

  private emitState(): void {
    this.opts.listener?.onState?.(this.modeState());
  }
}

function turnStateOf(t: TurnRecord): TurnState {
  return {
    turnId: t.turnId,
    phase: t.phase,
    startedAt: t.startedAt,
    wait: t.wait,
    ...(t.continues > 0 ? { continues: t.continues } : {}),
  };
}

/** The turn the page shows: the typed one, else the wake. */
function shownTurn(s: HostSession): TurnState | null {
  if (s.turn !== null) return turnStateOf(s.turn);
  if (s.wake === null) return null;
  return { turnId: s.wake.turnId, phase: s.wake.phase, startedAt: s.wake.startedAt, wait: null, origin: 'wake' };
}

/** A wake turn, a workflow run or a helper is live: work that uses the engine. */
function engineWork(s: HostSession): boolean {
  return s.wake !== null || s.runs.size > 0 || s.tracker.helperCount() > 0;
}

/** A command or monitor is live: work that needs only the process. */
function processWork(s: HostSession): boolean {
  return s.tracker.taskCount() > 0;
}

/** The agent's answer to a message, as the page reads it; null (an error envelope or any other shape) is `error`. */
function messageResult(kind: ReturnType<typeof readSubagentMessage>): SubagentMessage {
  switch (kind) {
    case 'accepted':
      return 'sent';
    case 'admission_uncertain':
      return 'unsure';
    case 'not_active':
      return 'not-ready';
    case 'saturated':
      return 'busy';
    case 'not_accepted_before_deadline':
      return 'late';
    case 'limit':
      return 'too-long';
    case 'rejected':
    case 'channel_closed':
      return 'gone';
    case 'unsupported_content':
    case null:
      return 'error';
  }
}

/**
 * A prompt of the session is open in `running`: the typed turn's, past its start, not between two prompts and with no
 * reply yet, or the wake's. A history op has none. A goal round counts from its start: the agent starts it by itself
 * at the round before's end, before its first line here makes it a wake.
 */
function steerable(s: HostSession, running: Running): boolean {
  if (s.op !== null) return false;
  const turn = s.turn;
  if (turn === null) return s.wake !== null ? s.wake.phase === 'running' : s.hot && s.goal === 'active';
  const prompt = turn.prompt;
  return (
    turn.phase === 'running' &&
    !turn.between &&
    prompt !== null &&
    prompt.client === running.process.client &&
    prompt.client.isPending(prompt.id)
  );
}

/** Engine work or a history op: what holds the conversation besides its typed turn. */
function hasBackground(s: HostSession): boolean {
  return engineWork(s) || s.op !== null;
}

function opOf(s: HostSession): HistoryOp | 'recap' | null {
  return s.op?.kind ?? (s.recap === null ? null : 'recap');
}

/** The prefix of the turn the agent runs for what reached it while idle (`notification_drain.rs`). */
const NOTIFICATIONS_WAKE = 'notifications-';
/** The prompt id of a run's wake is this, the run id, `-` and the revision (`run_loop.rs`). */
const WORKFLOW_WAKE_PREFIX = 'workflow-completed-';
const SUBAGENT_WAKE_PREFIX = 'subagent-completed-';

/** The prompt id the agent gives the wake a due one starts (grok `notification_bridge.rs`, `spawn.rs`, `run_loop.rs`). */
function wakePromptId(due: WakeDue): string {
  switch (due.kind) {
    case 'task':
      return `task-completed-${due.taskId}`;
    case 'subagent':
      return `${SUBAGENT_WAKE_PREFIX}${due.subagentId}`;
  }
}

/** The statuses the agent reports in a wake turn (`is_completion_reportable`). */
const REPORTED: ReadonlySet<string> = new Set(['interrupted', 'complete', 'failed', 'cancelled', 'budget_limited']);

/** The statuses of a run that waits on the person: only a resume goes on with it. */
const WAITING: ReadonlySet<string> = new Set([
  'user_paused',
  'back_off_paused',
  'no_progress_paused',
  'infra_paused',
  'blocked',
  'budget_limited',
]);

/** The statuses of a run that waits on the person that the agent's Stop takes: it refuses a run out of agents. */
const STOPPABLE_WAITS: ReadonlySet<string> = new Set([...WAITING].filter((status) => status !== 'budget_limited'));

/** How many runs that left `active` a session keeps for the page. */
const ENDED_RUNS_KEPT = 16;

/**
 * The statuses a run never leaves: the agent resumes a paused, failed or cancelled one under its id (grok `tracker.rs`
 * `is_resumable`), so its browser owner ends only here or with the session's key.
 */
const RUN_ENDS: ReadonlySet<string> = new Set(['interrupted', 'complete']);

/** The agent's tool that launches, checks, pauses, stops and resumes workflow runs. */
const WORKFLOW_TOOL = 'workflow';

/** The status a pause or stop leaves a run in. */
function verbMoves(verb: 'pause' | 'resume' | 'stop', status: string): boolean {
  return verb === 'stop' ? status === 'cancelled' : verb === 'pause' && status === 'user_paused';
}

function endStopping(run: RunRecord): void {
  run.stopping = false;
  run.stopBy = null;
  clearStopTimer(run);
}

function clearStopTimer(run: RunRecord): void {
  if (run.stopTimer !== null) clearTimeout(run.stopTimer);
  run.stopTimer = null;
}

function clearRunStateTimers(s: HostSession): void {
  for (const timer of s.runStateTimers.values()) clearTimeout(timer);
  s.runStateTimers.clear();
}

function clearStopTimers(s: HostSession): void {
  for (const run of s.runs.values()) clearStopTimer(run);
  for (const run of s.endedRuns.values()) clearStopTimer(run);
}

/** The runs whose agents the idle guard keeps: the live ones, and the ended ones that drain a stop. */
function runsHeld(s: HostSession): Set<string> {
  const held = new Set(s.runs.keys());
  for (const [runId, run] of s.endedRuns) if (run.stopping) held.add(runId);
  return held;
}

/** An ended run of the session waits on the person. */
function runsWait(s: HostSession): boolean {
  for (const run of s.endedRuns.values()) if (WAITING.has(run.status)) return true;
  return false;
}

/**
 * The hook batch the session waits on is over: its own `hook_execution`, the turn's end line, or the model's text or
 * thought stamped after the batch started. The agent sends the batch's start at once but buffers text, so a chunk made
 * before it can come after it (`P/acp/tracker.rs` `chunk_predates_hook_batch`); any other line ends nothing.
 */
function hookRunEnds(
  run: NonNullable<HostSession['hookRun']>,
  line: UpdateLine,
  hookLine: ReturnType<typeof readHookRun>,
): boolean {
  if (hookLine?.kind === 'ended')
    return (
      hookLine.event === run.state.event &&
      hookLine.tool === (run.state.tool ?? null) &&
      hookLine.promptId === run.promptId
    );
  const kind = line.update.sessionUpdate;
  if (line.xai) return kind === 'turn_completed';
  if (kind !== 'agent_message_chunk' && kind !== 'agent_thought_chunk') return false;
  const at = line.meta?.agentTimestampMs;
  return run.agentMs === null || typeof at !== 'number' || at > run.agentMs;
}

function runViews(s: HostSession): RunView[] {
  const view = (runId: string, run: RunRecord, live: boolean): RunView => ({
    runId,
    name: run.name,
    status: run.status,
    live,
    stopping: run.stopping,
    by: run.by,
    waiting: !live && WAITING.has(run.status),
    wakeDue: s.runWake?.runId === runId,
  });
  return [
    ...[...s.runs].map(([runId, run]) => view(runId, run, true)),
    ...[...s.endedRuns].map(([runId, run]) => view(runId, run, false)),
  ];
}

/**
 * The owner of a Work request: a helper of a live, not stopping run asks for that run (a helper of a gone run has
 * none); a live standalone helper asks for itself (an ended one has none); else the typed turn; else the wake turn;
 * else none.
 */
function ownerOf(s: HostSession, req: PermissionRequest): Owner | null {
  const runId = req.requester?.runId ?? null;
  if (runId !== null) {
    const run = s.runs.get(runId);
    return run === undefined || run.stopping ? null : { kind: 'run', runId };
  }
  const requester = req.requester;
  if (requester !== null) {
    const helper = s.tracker.agent(requester.sessionId);
    if (helper !== null) {
      if (helper.run !== null) {
        const run = s.runs.get(helper.run);
        return run === undefined || run.stopping ? null : { kind: 'run', runId: helper.run };
      }
      if (helper.stopping || s.op !== null) return null;
      if (!s.helperOwners.has(helper.childId))
        s.helperOwners.set(helper.childId, { childId: helper.childId, turn: null, wake: null, cancelled: false });
      const entry = s.helperOwners.get(helper.childId);
      if (entry?.cancelled === true) return null;
      if (entry?.turn !== null && entry?.turn !== undefined && (entry.turn.cancelled || entry.turn.recorded !== null)) {
        return null;
      }
      return { kind: 'helper', childId: helper.childId };
    }
    if (s.tracker.hasEndedHelper(requester.sessionId)) return null;
  }
  if (s.turn !== null) return { kind: 'turn', turn: s.turn };
  if (s.wake !== null) return { kind: 'wake', wake: s.wake };
  return null;
}

/** The `child` of an allowed mark: the asking helper's session, none for the session's own call. */
function childOf(s: HostSession, callSession: string): { child?: string } {
  return callSession === s.id ? {} : { child: callSession };
}

/** One Work request being decided, with its owner and where its call runs. */
interface Ask {
  proc: AgentProcess;
  session: HostSession;
  owner: Owner;
  req: PermissionRequest;
  /** The folder the request's paths are named from: the helper's own when it is not the Work folder. */
  place: WorkPlace;
  callSession: string;
  /** A helper whose folder is not the Work folder. */
  elsewhere: boolean;
  /** The app cannot read the command and the Work folder has never-allow rules: Bypass asks. */
  neverUnread?: true;
  /** A `read-pdf` launch: what the host read for its `pdf`. */
  pdf?: PdfFacts | null;
  /** A helper's `mlx_web` request in a Work session that has `mlx_web`. */
  helperWeb?: true;
  /**
   * An `mlx_browser` request with ordinary Work permissions (a helper's, or one a hook other than the guard asked for)
   * in a Work session that has `mlx_browser`: the call an allow mints a grant for (null when the app cannot read it).
   */
  helperBrowser?: BrowserCall | null;
  /** {@link helperBrowser} is a click, type or press on a known site: the agent tab it acts on, as the request came. */
  browserTab?: number | null;
}

/** After a mail read the user answers it in every mode: a helper's `mlx_web` call, or its browser `open` or `type`. */
function mailBound(ask: Ask): boolean {
  const call = ask.helperBrowser ?? null;
  return ask.helperWeb === true || call?.tool === 'browser_open' || call?.tool === 'browser_type';
}

/** A click, type or press: its grant names the site it acts on. */
function isBrowserAct(call: BrowserCall): boolean {
  return call.tool === 'browser_click' || call.tool === 'browser_type' || call.tool === 'browser_press';
}

/** Whether a permission answer is `allow-once`. */
function allowsOnce(answer: unknown): boolean {
  if (typeof answer !== 'object' || answer === null) return false;
  const outcome = (answer as { outcome?: unknown }).outcome;
  if (typeof outcome !== 'object' || outcome === null) return false;
  const picked = outcome as { outcome?: unknown; optionId?: unknown };
  return picked.outcome === 'selected' && picked.optionId === ALLOW_ONCE_OPTION_ID;
}

/** Update kinds that mean the agent is working. */
const WAKE_KINDS: ReadonlySet<string> = new Set([
  'user_message_chunk',
  'agent_message_chunk',
  'agent_thought_chunk',
  'tool_call',
  'tool_call_update',
  'plan',
]);

/**
 * A live count moves the conversation's count only while a turn or a wake runs: after a load the agent restarts from
 * the newest count it stored, which the disk already gave, and that can be an estimate.
 */
function countsMove(session: HostSession): boolean {
  return (session.turn !== null && session.turn.phase !== 'starting') || session.wake !== null;
}

/**
 * A turn end's count is the agent's current one (mlx-agent v0.3.10: measured after an answer, its estimate after any
 * other end), also when it lands after the turn's reply.
 */
function countedEnd(line: UpdateLine): boolean {
  return line.xai && line.update.sessionUpdate === 'turn_completed';
}

function withoutCount(meta: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  if (meta === undefined || !('totalTokens' in meta)) return meta;
  const rest = { ...meta };
  delete rest.totalTokens;
  return rest;
}

/** The request offers `allow-once` or `reject-once`, each with its own kind. */
function offersOnce(req: PermissionRequest): boolean {
  return req.options.some(
    (o) =>
      (o.optionId === ALLOW_ONCE_OPTION_ID && o.kind === 'allow_once') ||
      (o.optionId === REJECT_ONCE_OPTION_ID && o.kind === 'reject_once'),
  );
}

/** Characters of the asking part on a card. */
const AUTO_PART_MAX = 60;
/** Characters of a PDF's name on a card. */
const CARD_NAME_MAX = 200;
/** Characters of a monitor's description a wake row may name it by. */
const WAKE_DESCRIPTION_CHARS = 200;

/** The login name of the process, or undefined when the system has no entry for it. */
function processLogin(): string | undefined {
  try {
    return userInfo().username;
  } catch {
    return undefined;
  }
}

function callKey(sessionId: string, toolCallId: string): string {
  return `${sessionId}\n${toolCallId}`;
}

/** A Work folder's key: its real path with each part folded as the disk compares names. */
function folderKey(cwd: string): string {
  if (isWinPath(cwd)) {
    return cwd
      .replaceAll('/', '\\')
      .split('\\')
      .map((p) => foldName(p))
      .join('\\');
  }
  return cwd
    .split('/')
    .map((p) => foldName(p))
    .join('/');
}

/** Two folder keys that are the same folder, or one holds the other. */
function nestedFolders(a: string, b: string): boolean {
  return below(a, b) || below(b, a);
}

/** The id of a tool call this update reports as ended (`completed` or `failed`), else null. */
function endedCall(update: Record<string, unknown>): string | null {
  if (update.sessionUpdate !== 'tool_call_update' && update.sessionUpdate !== 'tool_call') return null;
  if (update.status !== 'completed' && update.status !== 'failed') return null;
  return typeof update.toolCallId === 'string' ? update.toolCallId : null;
}

/** The key a session's `mlx_web` holds for `provider`, or '' when it holds none. */
function keyOf(web: ChatWebEnv, provider: ProviderId): string {
  if (web.searchProvider === provider) return web.searchKey;
  if (web.fetchProvider === provider) return web.fetchKey;
  return '';
}

/** What the session was made as: the guard and the tool names go by it. */
function profileOf(mode: ChatMode, session: HostSession): SessionProfile {
  return mode === 'personal' && session.run !== null ? 'personal-run' : mode;
}

const ACCOUNT_SERVERS: readonly string[] = [GMAIL_SERVER_NAME, IMESSAGE_SERVER_NAME, GITHUB_SERVER_NAME];

/** The accounts whose server the session was started or loaded with. */
function accountsOf({ gmail, imessage, github }: HostSession): SessionAccounts {
  return { mail: gmail, messages: imessage, github };
}

/** Whether a session can fail like this because one of its servers did not start. */
function isServerFault(error: unknown): boolean {
  if (error instanceof AcpRpcError) return true;
  return error instanceof AgentHostError && ['profile-mismatch', 'agent-protocol-error'].includes(error.code);
}

/** The tool of `tools` that a call names, without its server. */
function calledTool(req: PermissionRequest, tools: readonly string[]): string {
  const name = webCallShape(req, tools)?.toolName ?? '';
  const at = name.indexOf('__');
  return at === -1 ? name : name.slice(at + 2);
}

/** The MCP servers a session was given: only Chat has `mlx_web` when neither search nor fetch is configured. */
function sessionServers(session: HostSession | undefined, mode: ChatMode = 'chat', hasWebServer = true): string[] {
  const setUp = hasWebServer && session !== undefined && session.ledgerFile !== null && workWebEnabled(session.web);
  const web = mode === 'chat' || setUp;
  return [
    ...(mode === 'personal' ? [PERSONAL_SERVER_NAME] : []),
    ...(web ? [WEB_SERVER_NAME] : []),
    ...(session?.browser === true ? [BROWSER_SERVER_NAME] : []),
    ...(session?.gmail === true ? [GMAIL_SERVER_NAME] : []),
    ...(session?.imessage === true ? [IMESSAGE_SERVER_NAME] : []),
    ...(session?.github === true ? [GITHUB_SERVER_NAME] : []),
    ...(session?.logins === true ? [LOGINS_SERVER_NAME] : []),
  ];
}

/** The owner id of a run's browser calls. */
function runOwnerId(runId: string): string {
  return `run:${runId}`;
}

/** The owner id of a standalone helper's browser calls. */
function helperOwnerId(childId: string): string {
  return `helper:${childId}`;
}

/** The owner id a browser grant names: the turn id of a typed turn or wake, `run:<id>` for a run's helper, `helper:<id>` for a standalone helper. */
function browserOwnerId(owner: Owner): string {
  if (owner.kind === 'turn') return owner.turn.turnId;
  if (owner.kind === 'wake') return owner.wake.turnId;
  if (owner.kind === 'helper') return helperOwnerId(owner.childId);
  return runOwnerId(owner.runId);
}

/** Work: the owner id of the session's own browser request on the ordinary card path; null for any other request. */
function ownBrowserOwner(ask: Ask): string | null {
  return ask.helperBrowser === undefined || ask.req.requester !== null ? null : browserOwnerId(ask.owner);
}

function isWebToolName(name: string): boolean {
  return name === 'use_tool' || (WEB_TOOL_KEYS as readonly string[]).includes(name);
}

/** A kept result of the app's `mlx_browser`: a direct call of its tools, or `use_tool` that its server answered. */
function isBrowserResult(entry: Extract<TranscriptEntry, { kind: 'tool' }>): boolean {
  if (entry.name === 'use_tool') return entry.server === BROWSER_SERVER_NAME;
  return (BROWSER_TOOL_KEYS as readonly string[]).includes(entry.name);
}

/** One ledger add of a browser result, live or replayed. */
function learnBrowser(ledger: AddressLedger, add: LedgerAdd): void {
  if ('url' in add) ledger.addPageUrl(add.url);
  else ledger.addBrowserText(add.text, add.headCut);
}

/** Child session ids referenced by subagent rows or subagent wakes in `entries`. */
function childIdsOf(entries: readonly TranscriptEntry[]): string[] {
  const out: string[] = [];
  for (const entry of entries) {
    if (entry.kind === 'subagent') {
      if (entry.childId !== '') out.push(entry.childId);
      if (entry.resumedFrom !== undefined && entry.resumedFrom !== '') out.push(entry.resumedFrom);
      if (entry.retryOf !== undefined && entry.retryOf !== '') out.push(entry.retryOf);
    } else if (entry.kind === 'wake' && entry.subagent !== undefined && entry.subagent.childId !== '') {
      out.push(entry.subagent.childId);
    }
  }
  return out;
}

/** Whether any string inside `value` holds `needle` (bounded depth: agent JSON is untrusted). */
function holdsText(value: unknown, needle: string, depth: number): boolean {
  if (typeof value === 'string') return value.includes(needle);
  if (depth > 32 || typeof value !== 'object' || value === null) return false;
  for (const item of Array.isArray(value) ? value : Object.values(value)) {
    if (holdsText(item, needle, depth + 1)) return true;
  }
  return false;
}

function isSuccess(result: unknown): boolean {
  return typeof result === 'object' && result !== null && (result as Record<string, unknown>).success === true;
}

/** False when the write failed; the older file (or none) stays: fewer addresses, never more. */
function saveLedgerFile(path: string | null, members: readonly string[]): boolean {
  if (path === null) return true;
  try {
    writeLedgerFile(path, members);
    return true;
  } catch {
    return false;
  }
}

function removeLedgerFile(path: string | null): void {
  if (path === null) return;
  try {
    unlinkSync(path);
  } catch {
    // Gone already, or the next start's sweep removes it.
  }
}

/**
 * Computes initial Work agent `NODE_OPTIONS` heap cap using only fresh running engine heartbeats.
 * When no local model is resident yet (`liveEngineBytes < 1 GiB`), `computeAgentMemoryBudget`
 * caps `nodeMaxOldSpaceMb` at `COLD_START_MAX_OLD_SPACE_MB` (32 GiB) without capping the live
 * guard's dynamic `budgetBytes`.
 */
function computeInitialNodeMaxOldSpaceMb(localLive: RuntimeLive | null): number {
  const freshLocalLive =
    localLive === null
      ? null
      : {
          ...localLive,
          processes: localLive.processes.filter((proc) => isFreshHeartbeat(proc)),
        };
  return computeAgentMemoryBudget({ totalRamBytes: totalmem(), localLive: freshLocalLive }).nodeMaxOldSpaceMb;
}
