/**
 * The route table: `(method, pattern)` → handler, with `:param` segments, plus
 * the THREAD that owns the handler.
 *
 * Pure data plus handler references — no transport, no matching logic (that is
 * `dispatch.ts`). Every transport walks this same table, so a route added here is
 * reachable over HTTP and over the Electron MessagePort bridge alike.
 *
 * Ownership is declared here and nowhere else: `runtime.ts` routes by this
 * marker rather than by a path list, so a route added later cannot silently land
 * on the wrong thread. The two variants also make it a TYPE error to move a route
 * across threads — a worker handler needs `dash`/`runIngest`, which the transport
 * thread does not have, and vice versa for the download manager.
 */

import {
  handlePersonalActivity,
  handlePersonalBatchUndo,
  handlePersonalChanges,
  handlePersonalChangeUndo,
  handlePersonalExport,
  handlePersonalJob,
  handlePersonalJobAdd,
  handlePersonalJobDelete,
  handlePersonalJobPatch,
  handlePersonalJobPreview,
  handlePersonalJobProposal,
  handlePersonalJobRestore,
  handlePersonalJobRun,
  handlePersonalJobs,
  handlePersonalJobsEnded,
  handlePersonalJobState,
  handlePersonalMessage,
  handlePersonalMessageAnswer,
  handlePersonalMessages,
  handlePersonalMessagesDone,
  handlePersonalMessagesRead,
  handlePersonalNoteAdd,
  handlePersonalNoteDelete,
  handlePersonalNotePatch,
  handlePersonalNotes,
  handlePersonalPause,
  handlePersonalPower,
  handlePersonalPrompt,
  handlePersonalReset,
  handlePersonalResume,
  handlePersonalRun,
  handlePersonalRunStop,
  handlePersonalSearch,
  handlePersonalSettings,
  handlePersonalSettingsPut,
  handlePersonalStart,
  handlePersonalState,
  handlePersonalThread,
  handlePersonalThreadPart,
  handlePersonalThreadPartDelete,
  handlePersonalToday,
  handlePersonalTyping,
} from '../personal/routes.js';
import type { Handler, MainApiContext, WorkerApiContext } from './context.js';
import { toFailure } from './errors.js';
import { handleAppUpdate, handleAppUpdateAction, handleWhatsNew, handleWhatsNewSeen } from './handlers/app.js';
import { handleCacheDiskLimitGet, handleCacheDiskLimitPut } from './handlers/cache-disk-limit.js';
import { handleCacheDelete, handleCacheGet } from './handlers/cache.js';
import {
  handleChatAgent,
  handleChatCancel,
  handleChatCompact,
  handleChatContext,
  handleChatRewind,
  handleChatFork,
  handleChatGoal,
  handleChatRecap,
  handleChatRewindPlan,
  handleChatStopRun,
  handleChatStopTask,
  handleChatStopSubagent,
  handleChatMessageSubagent,
  handleChatUnwatchSubagent,
  handleChatWatchSubagent,
  handleChatDeleteSchedule,
  handleChatConversations,
  handleChatCreate,
  handleChatDelete,
  handleChatDraftLeave,
  handleChatDraftPermissionMode,
  handleChatEngineUnload,
  handleChatInteraction,
  handleChatNeverRemove,
  handleChatNeverRules,
  handleChatPatch,
  handleChatPdfRead,
  handleChatPdfStage,
  handleChatPdfStageDelete,
  handleChatPermissionMode,
  handleChatPrompt,
  handleChatQueueClear,
  handleChatQueueEdit,
  handleChatQueueRelease,
  handleChatQueueRemove,
  handleChatQueueSend,
  handleChatState,
  handleChatUi,
  handleChatUiInput,
  handleChatUiPass,
  handleChatWorkAttachFile,
  handleChatWorkAttachFolder,
  handleChatWorkGit,
  handleChatWorkGitSwitch,
  handleChatWorkHooks,
  handleChatWorkSettings,
  handleChatWorkSettingsPut,
  handleChatWorkUpload,
  handleChatWorkUploadDelete,
} from './handlers/chat.js';
import { handleCodingAgents, handleCodingAgentAction } from './handlers/coding-agents.js';
import { handleContextCalls } from './handlers/context-calls.js';
import { handleDictation, handleDictationModels, handleDictationTranscribe } from './handlers/dictation.js';
import {
  handleDownloadAdoptPlan,
  handleDownloadLocatePlan,
  handleDownloadCancel,
  handleDownloadEventsUnsupported,
  handleDownloadStart,
  handleDownloadsList,
} from './handlers/downloads.js';
import { handleEngineStart, handleEngineStop } from './handlers/engine.js';
import {
  handleExportCheckCancel,
  handleExportCheckStart,
  handleExportCheckState,
  handleExportCheckText,
  handleExportSave,
  handleExportScan,
  handleReveal,
} from './handlers/export.js';
import {
  handleGithubAuth,
  handleGithubAuthRecheck,
  handleGithubRefs,
  handleGithubSwitches,
} from './handlers/github.js';
import {
  handleGmailAllowSend,
  handleGmailConnect,
  handleGmailConnectCancel,
  handleGmailConnectOpen,
  handleGmailDisconnect,
  handleGmailDraftDiscard,
  handleGmailDraftNotSent,
  handleGmailDrafts,
  handleGmailDraftSend,
  handleGmailState,
  handleGmailSwitches,
} from './handlers/gmail.js';
import { handleHealth } from './handlers/health.js';
import { handleHost } from './handlers/host.js';
import {
  handleImageDelete,
  handleImageFamilyDelete,
  handleImageFile,
  handleImageReveal,
  handleImagesDeleteFolders,
  handleImagesFailureDelete,
  handleImagesFailureRetry,
  handleImagesFolderReveal,
  handleImagesJobCancel,
  handleImagesRun,
  handleImagesState,
  handleImagesUnload,
} from './handlers/images.js';
import {
  handleIMessageChats,
  handleIMessageDraftDiscard,
  handleIMessageDraftNotSent,
  handleIMessageDrafts,
  handleIMessageDraftSend,
  handleIMessagePermissionOpen,
  handleIMessagePermissionPrompt,
  handleIMessageRemoteControl,
  handleIMessageState,
  handleIMessageSwitches,
  handleIMessageSync,
} from './handlers/imessage.js';
import { handleIngest } from './handlers/ingest.js';
import {
  handleMetricsDistributions,
  handleMetricsModels,
  handleMetricsSpeculative,
  handleMetricsSummary,
  handleMetricsTimeseries,
  handleMetricsTurns,
} from './handlers/metrics.js';
import {
  handleCatalog,
  handleCatalogUpdates,
  handleDeleteModel,
  handleModels,
  handleCodingAgentModels,
} from './handlers/models.js';
import { handleLoginAnswer } from './handlers/onepassword-asks.js';
import {
  handleBookAdd,
  handleBookCandidates,
  handleBookFields,
  handleBookKeyAdd,
  handleBookKeyRemove,
  handleBookRemove,
  handleBookSettings,
  handleBookState,
  handleBookUsernames,
} from './handlers/onepassword-book.js';
import {
  handlePeekCancel,
  handlePeekClear,
  handlePeekFill,
  handlePeekMake,
  handlePeekMatch,
  handlePeekNever,
  handlePeekNotNow,
  handlePeekOffer,
  handlePeekOpenOnePassword,
  handlePeekPasskeySeen,
  handlePeekSave,
  handlePeekSearch,
  handlePeekUpdate,
} from './handlers/onepassword-peek.js';
import {
  handleOnePasswordCancel,
  handleOnePasswordCheck,
  handleOnePasswordCliAccounts,
  handleOnePasswordConnect,
  handleOnePasswordRemove,
  handleOnePasswordState,
  handleOnePasswordSwitch,
} from './handlers/onepassword.js';
import { handlePrefixCacheDelete, handlePrefixCacheGet } from './handlers/prefix-cache.js';
import {
  handleProviderKeyDelete,
  handleProviderKeyPut,
  handleProviderSelection,
  handleProvidersList,
  handleProviderValidate,
} from './handlers/providers.js';
import {
  handleManagedCatalog,
  handleManagedCatalogUpdates,
  handleManagedDownloadCancel,
  handleManagedDownloads,
  handleManagedDownloadStart,
  handleManagedEngineStart,
  handleManagedEngineStop,
  handleManagedHost,
  handleManagedModels,
  handleRemoteAddManualHost,
  handleRemoteCancelPairRequest,
  handleRemoteClearPairRequest,
  handleRemoteCloudflareAddress,
  handleRemoteCloudflareCancel,
  handleRemoteCloudflarePickAccount,
  handleRemoteCloudflareRetry,
  handleRemoteCloudflareSetUp,
  handleRemoteCloudflareSignIn,
  handleRemoteCloudflareToken,
  handleRemoteCloudflareTurnOff,
  handleRemoteConnect,
  handleRemoteDiscover,
  handleRemoteForgetHost,
  handleRemoteFs,
  handleRemoteHostUpdate,
  handleRemotePairCancel,
  handleRemotePairHost,
  handleRemotePairRequestApprove,
  handleRemotePairRequestDeny,
  handleRemotePairStart,
  handleRemoteRequestPair,
  handleRemoteRevokeDevice,
  handleRemoteState,
} from './handlers/remote.js';
import { handleRuntimeLive } from './handlers/runtime-live.js';
import { handleRuntimeSeries } from './handlers/runtime.js';
import {
  handlePersonalSessionDetail,
  handleSessionDelete,
  handleSessionDetail,
  handleSessionPicture,
  handleSessionPromptPictures,
  handleSessionRename,
  handleSessionsList,
  handleSessionTimeline,
} from './handlers/sessions.js';
import {
  handleSkillDetail,
  handleSkillsCancelPlan,
  handleSkillsCheckUpdates,
  handleSkillsInstall,
  handleSkillsList,
  handleSkillsMarketplaceAdd,
  handleSkillsMarketplaceRefresh,
  handleSkillsMarketplaceRemove,
  handleSkillsMarketplacesList,
  handleSkillsPlan,
  handleSkillsRemove,
  handleSkillsUpdate,
} from './handlers/skills.js';
import { handleStandbyGet, handleStandbyPut } from './handlers/standby.js';
import {
  handleSystemOneHistoryDelete,
  handleSystemOneJobCancel,
  handleSystemOneJobGet,
  handleSystemOneRun,
  handleSystemOneState,
  handleSystemOneUnload,
} from './handlers/systemone.js';
import { handleTokenActivity } from './handlers/token-activity.js';

/** Which thread answers a route. */
export type RouteThread = 'main' | 'worker';

interface RouteShape {
  method: string;
  segments: string[];
  /**
   * Status the HTTP adapter answers on success. Defaults to 200; a route that
   * only ACCEPTS work (the download start) declares 202 here instead of the
   * handler knowing anything about status codes.
   */
  successStatus?: number;
  /**
   * A long-lived stream the transport owns end to end (SSE framing, heartbeats,
   * backpressure). Kept in the table so path/method matching — and therefore the
   * 405-vs-404 distinction — stays identical for it, but intercepted by the
   * transport before `dispatch` ever runs its handler.
   */
  stream?: true;
}

/** Answered on the transport thread, which owns the download manager. */
export interface MainRoute extends RouteShape {
  thread: 'main';
  handler: Handler<MainApiContext>;
}

/** Answered on the database worker, which owns SQLite and the synchronous FS walks. */
export interface WorkerRoute extends RouteShape {
  thread: 'worker';
  handler: Handler<WorkerApiContext>;
}

export type Route = MainRoute | WorkerRoute;

type RouteExtra = Omit<RouteShape, 'method' | 'segments'>;

function segmentsOf(pattern: string): string[] {
  return pattern.split('/').filter((s) => s.length > 0);
}

function mainRoute(method: string, pattern: string, handler: Handler<MainApiContext>, extra?: RouteExtra): MainRoute {
  return { thread: 'main', method, segments: segmentsOf(pattern), handler, ...extra };
}

function workerRoute(
  method: string,
  pattern: string,
  handler: Handler<WorkerApiContext>,
  extra?: RouteExtra,
): WorkerRoute {
  return { thread: 'worker', method, segments: segmentsOf(pattern), handler, ...extra };
}

/** For a handler that reads the trace totals over a range. One turn by its id needs no totals. */
function withTotals(handler: Handler<WorkerApiContext>): Handler<WorkerApiContext> {
  return async (ctx, req) => {
    if (!req.query.has('traceId')) await ctx.traceTotalsSettled?.();
    return handler(ctx, req);
  };
}

/** The Cache page is where a person frees space, so it answers without the turns when they cannot be read in time. */
const cacheGet: Handler<WorkerApiContext> = async (ctx) => {
  let missing: string | null = null;
  try {
    await ctx.traceTotalsSettled?.();
  } catch (err) {
    missing = toFailure(err).message;
  }
  return handleCacheGet(ctx, missing);
};

export const ROUTES: Route[] = [
  // Health answers from the worker deliberately: a supervisor pinging it wants to
  // know the thread that holds the database is still servicing messages, which a
  // reply from the transport thread would not tell it.
  workerRoute('GET', '/health', handleHealth),
  // Alias under `/api` so the health check is reachable through the UI dev
  // server's `/api` proxy (which does not forward the bare `/health`).
  workerRoute('GET', '/api/health', handleHealth),
  workerRoute('GET', '/api/models', handleModels),
  mainRoute('GET', '/api/coding-agents', handleCodingAgents),
  workerRoute('GET', '/api/coding-agents/models', handleCodingAgentModels),
  mainRoute('POST', '/api/coding-agents', handleCodingAgentAction),
  workerRoute('DELETE', '/api/models/:name', handleDeleteModel),
  workerRoute('GET', '/api/catalog', handleCatalog),
  mainRoute('GET', '/api/catalog/updates', handleCatalogUpdates),
  // Answers on the transport thread so the cards never wait for the worker.
  mainRoute('GET', '/api/host', handleHost),
  // The download routes stay on the transport thread: network I/O and progress
  // events must never queue behind a synchronous query, and a cancel click has to
  // be RECEIVED while one is running.
  mainRoute('GET', '/api/downloads', handleDownloadsList),
  mainRoute('POST', '/api/downloads', handleDownloadStart, { successStatus: 202 }),
  mainRoute('POST', '/api/downloads/adopt-plan', handleDownloadAdoptPlan),
  // On the transport thread so the plan agrees with the job queue; it reads the picked folder with async fs only.
  mainRoute('POST', '/api/downloads/locate-plan', handleDownloadLocatePlan),
  mainRoute('DELETE', '/api/downloads/:id', handleDownloadCancel),
  mainRoute('GET', '/api/downloads/:id/events', handleDownloadEventsUnsupported, { stream: true }),
  workerRoute('GET', '/api/metrics/models', withTotals(handleMetricsModels)),
  workerRoute('GET', '/api/metrics/summary', withTotals(handleMetricsSummary)),
  workerRoute('GET', '/api/metrics/timeseries', withTotals(handleMetricsTimeseries)),
  workerRoute('GET', '/api/metrics/token-activity', withTotals(handleTokenActivity)),
  workerRoute('GET', '/api/metrics/context-calls', handleContextCalls),
  workerRoute('GET', '/api/metrics/distributions', withTotals(handleMetricsDistributions)),
  workerRoute('GET', '/api/metrics/speculative', withTotals(handleMetricsSpeculative)),
  workerRoute('GET', '/api/metrics/turns', withTotals(handleMetricsTurns)),
  workerRoute('GET', '/api/runtime/series', handleRuntimeSeries),
  // Small files read with async fs on the transport thread; no database involved.
  mainRoute('GET', '/api/runtime/live', handleRuntimeLive),
  // The desktop app's engine Start / Stop: a message to MAIN, never a wait on the worker.
  mainRoute('POST', '/api/engine/start', handleEngineStart),
  mainRoute('POST', '/api/engine/stop', handleEngineStop),
  workerRoute('GET', '/api/cache', cacheGet),
  workerRoute('DELETE', '/api/cache', handleCacheDelete),
  // The saved limit for the NEXT engine start: async fs on the transport thread, no database or scan involved, and
  // deliberately not part of the engine-reported quota on `/api/cache`.
  mainRoute('GET', '/api/engine/standby', handleStandbyGet),
  mainRoute('PUT', '/api/engine/standby', handleStandbyPut),
  mainRoute('GET', '/api/cache/disk-limit', handleCacheDiskLimitGet),
  mainRoute('PUT', '/api/cache/disk-limit', handleCacheDiskLimitPut),
  workerRoute('GET', '/api/cache/prefix', handlePrefixCacheGet),
  workerRoute('DELETE', '/api/cache/prefix/:namespace', handlePrefixCacheDelete),
  workerRoute('POST', '/api/ingest', handleIngest),
  workerRoute('GET', '/api/sessions', handleSessionsList),
  workerRoute('GET', '/api/sessions/:id', handleSessionDetail),
  workerRoute('GET', '/api/sessions/:id/timeline', handleSessionTimeline),
  workerRoute('GET', '/api/sessions/:id/pictures/:call/:n', handleSessionPicture),
  // The transport answers its live keys from the Chat service first (`runtime.ts`); the worker reads the disk ones.
  workerRoute('GET', '/api/sessions/:id/prompt-pictures', handleSessionPromptPictures),
  // For the Chat service only (`runtime.ts`): it answers the thread of Personal under the routes of Personal.
  workerRoute('GET', '/api/sessions/:id/personal', handlePersonalSessionDetail),
  // Export for debug: the session files read and the zip written with synchronous fs. The transport adds the app's
  // secrets and the setup to the scan call before it goes to the worker (`runtime.ts`).
  workerRoute('POST', '/api/sessions/:id/export/scan', handleExportScan),
  workerRoute('POST', '/api/sessions/:id/export', handleExportSave),
  workerRoute('POST', '/api/sessions/:id/export/check-text', handleExportCheckText),
  mainRoute('POST', '/api/sessions/:id/export/check', handleExportCheckStart),
  mainRoute('GET', '/api/sessions/:id/export/check/:check', handleExportCheckState),
  mainRoute('DELETE', '/api/sessions/:id/export/check/:check', handleExportCheckCancel),
  workerRoute('PATCH', '/api/sessions/:id', handleSessionRename),
  workerRoute('DELETE', '/api/sessions/:id', handleSessionDelete),
  // Voice input holds a call to the engine open for as long as the models work.
  mainRoute('GET', '/api/dictation/models', handleDictationModels),
  mainRoute('POST', '/api/dictation/transcribe', handleDictationTranscribe),
  mainRoute('POST', '/api/dictation', handleDictation),
  // Chat routes own agent processes and their streams, so they live with the transport. Only the list reads the
  // session folders synchronously, on the worker.
  mainRoute('GET', '/api/chat/state', handleChatState),
  mainRoute('GET', '/api/chat/ui', handleChatUi),
  workerRoute('GET', '/api/chat/conversations', handleChatConversations),
  mainRoute('POST', '/api/chat/conversations', handleChatCreate, { successStatus: 201 }),
  mainRoute('POST', '/api/chat/conversations/:id/prompt', handleChatPrompt, { successStatus: 202 }),
  mainRoute('POST', '/api/chat/conversations/:id/ui/input', handleChatUiInput, { successStatus: 202 }),
  mainRoute('POST', '/api/chat/conversations/:id/ui/pass', handleChatUiPass, { successStatus: 202 }),
  mainRoute('POST', '/api/chat/conversations/:id/cancel', handleChatCancel),
  mainRoute('PATCH', '/api/chat/conversations/:id/queue/:qid', handleChatQueueEdit),
  mainRoute('DELETE', '/api/chat/conversations/:id/queue/:qid', handleChatQueueRemove),
  mainRoute('DELETE', '/api/chat/conversations/:id/queue', handleChatQueueClear),
  mainRoute('POST', '/api/chat/conversations/:id/queue/release', handleChatQueueRelease),
  mainRoute('POST', '/api/chat/conversations/:id/queue/:qid/send', handleChatQueueSend),
  mainRoute('POST', '/api/chat/conversations/:id/compact', handleChatCompact, { successStatus: 202 }),
  mainRoute('GET', '/api/chat/conversations/:id/context', handleChatContext),
  mainRoute('POST', '/api/chat/conversations/:id/rewind/plan', handleChatRewindPlan),
  mainRoute('POST', '/api/chat/conversations/:id/rewind', handleChatRewind, { successStatus: 202 }),
  mainRoute('POST', '/api/chat/conversations/:id/fork', handleChatFork),
  mainRoute('POST', '/api/chat/conversations/:id/recap', handleChatRecap, { successStatus: 202 }),
  mainRoute('POST', '/api/chat/conversations/:id/goal', handleChatGoal, { successStatus: 202 }),
  mainRoute('POST', '/api/chat/conversations/:id/pdf-read', handleChatPdfRead, { successStatus: 202 }),
  mainRoute('POST', '/api/chat/conversations/:id/runs/:runId/stop', handleChatStopRun),
  mainRoute('POST', '/api/chat/conversations/:id/tasks/:taskId/stop', handleChatStopTask),
  mainRoute('POST', '/api/chat/conversations/:id/subagents/:childId/stop', handleChatStopSubagent),
  mainRoute('POST', '/api/chat/conversations/:id/subagents/:childId/message', handleChatMessageSubagent),
  mainRoute('POST', '/api/chat/conversations/:id/subagents/:childId/watch', handleChatWatchSubagent),
  mainRoute('DELETE', '/api/chat/conversations/:id/subagents/:childId/watch', handleChatUnwatchSubagent),
  mainRoute('POST', '/api/chat/conversations/:id/schedules/:scheduleId/delete', handleChatDeleteSchedule),
  mainRoute('POST', '/api/chat/conversations/:id/interactions/:iid', handleChatInteraction),
  mainRoute('GET', '/api/chat/conversations/:id/never', handleChatNeverRules),
  mainRoute('DELETE', '/api/chat/conversations/:id/never/:ruleId', handleChatNeverRemove),
  mainRoute('POST', '/api/chat/conversations/:id/permission-mode', handleChatPermissionMode),
  mainRoute('POST', '/api/chat/drafts/:draft/permission-mode', handleChatDraftPermissionMode),
  mainRoute('DELETE', '/api/chat/drafts/:draft/permission-mode', handleChatDraftLeave),
  mainRoute('POST', '/api/chat/pdf-stage', handleChatPdfStage),
  mainRoute('DELETE', '/api/chat/pdf-stage/:stage', handleChatPdfStageDelete),
  mainRoute('GET', '/api/chat/work/hooks', handleChatWorkHooks),
  mainRoute('GET', '/api/chat/work/git', handleChatWorkGit),
  mainRoute('GET', '/api/chat/work/attach-folder', handleChatWorkAttachFolder),
  mainRoute('GET', '/api/chat/work/attach-file', handleChatWorkAttachFile),
  mainRoute('PUT', '/api/chat/work/uploads/:upload', handleChatWorkUpload),
  mainRoute('DELETE', '/api/chat/work/uploads/:upload', handleChatWorkUploadDelete),
  mainRoute('POST', '/api/chat/work/git/switch', handleChatWorkGitSwitch),
  mainRoute('GET', '/api/chat/work/settings', handleChatWorkSettings),
  mainRoute('PUT', '/api/chat/work/settings', handleChatWorkSettingsPut),
  mainRoute('PATCH', '/api/chat/conversations/:id', handleChatPatch),
  mainRoute('DELETE', '/api/chat/conversations/:id', handleChatDelete),
  mainRoute('POST', '/api/chat/agent', handleChatAgent),
  mainRoute('POST', '/api/chat/engine/unload', handleChatEngineUnload),
  // User and project skills installer, updater, and marketplace manager.
  mainRoute('GET', '/api/skills', handleSkillsList),
  mainRoute('DELETE', '/api/skills', handleSkillsRemove),
  mainRoute('GET', '/api/skills/detail', handleSkillDetail),
  mainRoute('POST', '/api/skills/plan', handleSkillsPlan),
  mainRoute('POST', '/api/skills/install', handleSkillsInstall),
  mainRoute('POST', '/api/skills/check-updates', handleSkillsCheckUpdates),
  mainRoute('POST', '/api/skills/update', handleSkillsUpdate),
  mainRoute('GET', '/api/skills/marketplaces', handleSkillsMarketplacesList),
  mainRoute('POST', '/api/skills/marketplaces', handleSkillsMarketplaceAdd),
  mainRoute('DELETE', '/api/skills/plan/:id', handleSkillsCancelPlan),
  mainRoute('DELETE', '/api/skills/marketplaces/:name', handleSkillsMarketplaceRemove),
  mainRoute('POST', '/api/skills/marketplaces/:name/refresh', handleSkillsMarketplaceRefresh),
  // Provider routes call the Keychain and the provider APIs and hold the provider lock, with the Chat service.
  mainRoute('GET', '/api/providers', handleProvidersList),
  mainRoute('PUT', '/api/providers/selection', handleProviderSelection),
  mainRoute('PUT', '/api/providers/:id/key', handleProviderKeyPut),
  mainRoute('DELETE', '/api/providers/:id/key', handleProviderKeyDelete),
  mainRoute('POST', '/api/providers/:id/validate', handleProviderValidate),
  // Gmail routes call the Keychain, Google and a loopback listener, and hold the Gmail lock.
  mainRoute('GET', '/api/gmail', handleGmailState),
  mainRoute('POST', '/api/gmail/connect', handleGmailConnect),
  mainRoute('POST', '/api/gmail/connect/open', handleGmailConnectOpen),
  mainRoute('POST', '/api/gmail/connect/cancel', handleGmailConnectCancel),
  mainRoute('POST', '/api/gmail/allow-send', handleGmailAllowSend),
  mainRoute('PUT', '/api/gmail/switches', handleGmailSwitches),
  mainRoute('POST', '/api/gmail/disconnect', handleGmailDisconnect),
  mainRoute('GET', '/api/gmail/conversations/:id/drafts', handleGmailDrafts),
  mainRoute('POST', '/api/gmail/conversations/:id/drafts/:call/send', handleGmailDraftSend),
  mainRoute('POST', '/api/gmail/conversations/:id/drafts/:call/discard', handleGmailDraftDiscard),
  mainRoute('POST', '/api/gmail/conversations/:id/drafts/:call/not-sent', handleGmailDraftNotSent),
  // iMessage routes probe macOS TCC, sync the read-only local mirror, manage outbound drafts and remote control.
  mainRoute('GET', '/api/imessage', handleIMessageState),
  mainRoute('POST', '/api/imessage/permissions/open', handleIMessagePermissionOpen),
  mainRoute('POST', '/api/imessage/permissions/prompt', handleIMessagePermissionPrompt),
  mainRoute('POST', '/api/imessage/sync', handleIMessageSync),
  mainRoute('PUT', '/api/imessage/switches', handleIMessageSwitches),
  mainRoute('PUT', '/api/imessage/remote-control', handleIMessageRemoteControl),
  mainRoute('GET', '/api/imessage/chats', handleIMessageChats),
  mainRoute('GET', '/api/imessage/conversations/:id/drafts', handleIMessageDrafts),
  mainRoute('POST', '/api/imessage/conversations/:id/drafts/:call/send', handleIMessageDraftSend),
  mainRoute('POST', '/api/imessage/conversations/:id/drafts/:call/discard', handleIMessageDraftDiscard),
  mainRoute('POST', '/api/imessage/conversations/:id/drafts/:call/not-sent', handleIMessageDraftNotSent),
  // gh runs as a child process and talks to the network, so its routes stay with the transport.
  mainRoute('GET', '/api/github/auth', handleGithubAuth),
  mainRoute('POST', '/api/github/auth/recheck', handleGithubAuthRecheck),
  mainRoute('PUT', '/api/github/switches', handleGithubSwitches),
  mainRoute('GET', '/api/github/refs', handleGithubRefs),
  // 1Password: file checks, `op account list`, and Connect through MAIN to the 1Password helper.
  mainRoute('GET', '/api/onepassword', handleOnePasswordState),
  mainRoute('POST', '/api/onepassword/check', handleOnePasswordCheck),
  mainRoute('GET', '/api/onepassword/cli-accounts', handleOnePasswordCliAccounts),
  mainRoute('GET', '/api/onepassword/switch', handleOnePasswordSwitch),
  mainRoute('POST', '/api/onepassword/connect', handleOnePasswordConnect),
  mainRoute('POST', '/api/onepassword/connect/cancel', handleOnePasswordCancel),
  mainRoute('DELETE', '/api/onepassword/accounts/:id', handleOnePasswordRemove),
  // The Password book: a small file, and the item list, an item's fields and Add through MAIN to the 1Password helper.
  mainRoute('GET', '/api/onepassword/book', handleBookState),
  mainRoute('GET', '/api/onepassword/book/candidates', handleBookCandidates),
  mainRoute('POST', '/api/onepassword/book/usernames', handleBookUsernames),
  mainRoute('POST', '/api/onepassword/book', handleBookAdd),
  mainRoute('DELETE', '/api/onepassword/book/:id', handleBookRemove),
  mainRoute('PUT', '/api/onepassword/book/settings', handleBookSettings),
  mainRoute('GET', '/api/onepassword/book/fields', handleBookFields),
  mainRoute('POST', '/api/onepassword/book/keys', handleBookKeyAdd),
  mainRoute('DELETE', '/api/onepassword/book/keys/:id', handleBookKeyRemove),
  // Peek sign-in: the book's hint for a page, search, and the fill, Cancel, Clear and Open in 1Password through MAIN.
  mainRoute('POST', '/api/onepassword/peek/match', handlePeekMatch),
  mainRoute('POST', '/api/onepassword/peek/fill', handlePeekFill),
  mainRoute('POST', '/api/onepassword/peek/cancel', handlePeekCancel),
  mainRoute('POST', '/api/onepassword/peek/clear', handlePeekClear),
  mainRoute('GET', '/api/onepassword/peek/search', handlePeekSearch),
  mainRoute('POST', '/api/onepassword/peek/open-1password', handlePeekOpenOnePassword),
  // Save what the person typed into a page, or Make a strong password: the value stays in MAIN and the helper.
  mainRoute('POST', '/api/onepassword/peek/offer', handlePeekOffer),
  mainRoute('POST', '/api/onepassword/peek/save', handlePeekSave),
  mainRoute('POST', '/api/onepassword/peek/update', handlePeekUpdate),
  mainRoute('POST', '/api/onepassword/peek/make', handlePeekMake),
  mainRoute('POST', '/api/onepassword/peek/not-now', handlePeekNotNow),
  mainRoute('POST', '/api/onepassword/peek/never', handlePeekNever),
  // A Peek page asked for a passkey: its book logins get the Passkey chip.
  mainRoute('POST', '/api/onepassword/peek/passkey-seen', handlePeekPasskeySeen),
  // An agent's sign-in card: Fill once or Deny, from a window on this device only.
  mainRoute('POST', '/api/onepassword/asks/:conversationId/:interactionId', handleLoginAnswer),
  // System One (Clairic + CLEF) async job proxy and history live on the transport thread.
  mainRoute('GET', '/api/systemone/state', handleSystemOneState),
  mainRoute('POST', '/api/systemone/run', handleSystemOneRun, { successStatus: 202 }),
  mainRoute('GET', '/api/systemone/jobs/:id', handleSystemOneJobGet),
  mainRoute('POST', '/api/systemone/jobs/:id/cancel', handleSystemOneJobCancel),
  mainRoute('DELETE', '/api/systemone/history', handleSystemOneHistoryDelete),
  mainRoute('POST', '/api/systemone/unload', handleSystemOneUnload),
  // Personal: its own store on this thread, which nothing else opens.
  mainRoute('GET', '/api/personal/state', handlePersonalState),
  mainRoute('GET', '/api/personal/settings', handlePersonalSettings),
  mainRoute('PUT', '/api/personal/settings', handlePersonalSettingsPut),
  mainRoute('POST', '/api/personal/start', handlePersonalStart),
  mainRoute('POST', '/api/personal/power', handlePersonalPower),
  mainRoute('POST', '/api/personal/pause', handlePersonalPause),
  mainRoute('POST', '/api/personal/resume', handlePersonalResume),
  mainRoute('POST', '/api/personal/reset', handlePersonalReset),
  mainRoute('POST', '/api/personal/typing', handlePersonalTyping),
  mainRoute('GET', '/api/personal/today', handlePersonalToday),
  mainRoute('GET', '/api/personal/thread', handlePersonalThread),
  mainRoute('GET', '/api/personal/thread/:id', handlePersonalThreadPart),
  mainRoute('DELETE', '/api/personal/thread/:id', handlePersonalThreadPartDelete),
  mainRoute('GET', '/api/personal/search', handlePersonalSearch),
  mainRoute('POST', '/api/personal/prompt', handlePersonalPrompt, { successStatus: 202 }),
  mainRoute('GET', '/api/personal/messages', handlePersonalMessages),
  mainRoute('POST', '/api/personal/messages/read', handlePersonalMessagesRead),
  mainRoute('POST', '/api/personal/messages/done', handlePersonalMessagesDone),
  mainRoute('GET', '/api/personal/messages/:id', handlePersonalMessage),
  mainRoute('POST', '/api/personal/messages/:id/answer', handlePersonalMessageAnswer),
  mainRoute('GET', '/api/personal/jobs', handlePersonalJobs),
  mainRoute('POST', '/api/personal/jobs', handlePersonalJobAdd),
  // Before `:id`, which would take the word for an id.
  mainRoute('GET', '/api/personal/jobs/ended', handlePersonalJobsEnded),
  mainRoute('POST', '/api/personal/jobs/preview', handlePersonalJobPreview),
  mainRoute('GET', '/api/personal/jobs/:id', handlePersonalJob),
  mainRoute('PATCH', '/api/personal/jobs/:id', handlePersonalJobPatch),
  mainRoute('DELETE', '/api/personal/jobs/:id', handlePersonalJobDelete),
  mainRoute('POST', '/api/personal/jobs/:id/restore', handlePersonalJobRestore),
  mainRoute('POST', '/api/personal/jobs/:id/state', handlePersonalJobState),
  mainRoute('POST', '/api/personal/jobs/:id/proposal', handlePersonalJobProposal),
  mainRoute('POST', '/api/personal/jobs/:id/run', handlePersonalJobRun, { successStatus: 202 }),
  mainRoute('GET', '/api/personal/runs/:id', handlePersonalRun),
  mainRoute('POST', '/api/personal/runs/:id/stop', handlePersonalRunStop),
  mainRoute('GET', '/api/personal/notes', handlePersonalNotes),
  mainRoute('POST', '/api/personal/notes', handlePersonalNoteAdd),
  mainRoute('PATCH', '/api/personal/notes/:id', handlePersonalNotePatch),
  mainRoute('DELETE', '/api/personal/notes/:id', handlePersonalNoteDelete),
  mainRoute('GET', '/api/personal/changes', handlePersonalChanges),
  mainRoute('POST', '/api/personal/changes/:id/undo', handlePersonalChangeUndo),
  mainRoute('POST', '/api/personal/batches/:id/undo', handlePersonalBatchUndo),
  mainRoute('GET', '/api/personal/export', handlePersonalExport),
  mainRoute('GET', '/api/personal/activity', handlePersonalActivity),
  // The Images page: pictures on disk with async fs, and the line of runs for the engine.
  mainRoute('GET', '/api/images/state', handleImagesState),
  mainRoute('POST', '/api/images/run', handleImagesRun, { successStatus: 202 }),
  mainRoute('POST', '/api/images/jobs/:id/cancel', handleImagesJobCancel),
  mainRoute('POST', '/api/images/failures/:id/retry', handleImagesFailureRetry, { successStatus: 202 }),
  mainRoute('DELETE', '/api/images/failures/:id', handleImagesFailureDelete),
  mainRoute('GET', '/api/images/:id/file', handleImageFile),
  mainRoute('DELETE', '/api/images/:id', handleImageDelete),
  mainRoute('DELETE', '/api/images/families/:id', handleImageFamilyDelete),
  mainRoute('POST', '/api/images/:id/reveal', handleImageReveal),
  mainRoute('POST', '/api/images/reveal-folder', handleImagesFolderReveal),
  mainRoute('POST', '/api/images/unload', handleImagesUnload),
  mainRoute('POST', '/api/images/delete-folders', handleImagesDeleteFolders),
  // What's new after an update: one small file, read and written with async fs.
  mainRoute('GET', '/api/app/whats-new', handleWhatsNew),
  mainRoute('POST', '/api/app/whats-new/seen', handleWhatsNewSeen),
  // The app's own update: MAIN's last state in memory, and a message to MAIN.
  mainRoute('GET', '/api/app/update', handleAppUpdate),
  mainRoute('POST', '/api/app/update', handleAppUpdateAction),
  // Show a saved debug export in Finder: a message to MAIN.
  mainRoute('POST', '/api/app/reveal', handleReveal),
  // Remote access: MAIN's PQ TLS host/client manager plus the safe remote directory browser.
  mainRoute('GET', '/api/remote/state', handleRemoteState),
  mainRoute('PUT', '/api/remote/host', handleRemoteHostUpdate),
  mainRoute('POST', '/api/remote/host/pair/start', handleRemotePairStart),
  mainRoute('POST', '/api/remote/host/pair/cancel', handleRemotePairCancel),
  mainRoute('POST', '/api/remote/host/pair/requests/:id/approve', handleRemotePairRequestApprove),
  mainRoute('POST', '/api/remote/host/pair/requests/:id/deny', handleRemotePairRequestDeny),
  mainRoute('DELETE', '/api/remote/host/devices/:id', handleRemoteRevokeDevice),
  mainRoute('POST', '/api/remote/discover', handleRemoteDiscover),
  mainRoute('POST', '/api/remote/pair', handleRemotePairHost),
  mainRoute('POST', '/api/remote/pair/request', handleRemoteRequestPair),
  mainRoute('POST', '/api/remote/pair/request/cancel', handleRemoteCancelPairRequest),
  mainRoute('POST', '/api/remote/pair/request/clear', handleRemoteClearPairRequest),
  mainRoute('POST', '/api/remote/hosts/manual', handleRemoteAddManualHost),
  mainRoute('DELETE', '/api/remote/hosts/:id', handleRemoteForgetHost),
  mainRoute('GET', '/api/remote/hosts/:hostId/host', handleManagedHost),
  mainRoute('GET', '/api/remote/hosts/:hostId/models', handleManagedModels),
  mainRoute('GET', '/api/remote/hosts/:hostId/catalog', handleManagedCatalog),
  mainRoute('GET', '/api/remote/hosts/:hostId/catalog/updates', handleManagedCatalogUpdates),
  mainRoute('GET', '/api/remote/hosts/:hostId/downloads', handleManagedDownloads),
  mainRoute('POST', '/api/remote/hosts/:hostId/downloads', handleManagedDownloadStart, { successStatus: 202 }),
  mainRoute('DELETE', '/api/remote/hosts/:hostId/downloads/:id', handleManagedDownloadCancel),
  mainRoute('POST', '/api/remote/hosts/:hostId/engine/start', handleManagedEngineStart),
  mainRoute('POST', '/api/remote/hosts/:hostId/engine/stop', handleManagedEngineStop),
  mainRoute('POST', '/api/remote/connect', handleRemoteConnect),
  mainRoute('GET', '/api/remote/fs', handleRemoteFs),
  mainRoute('POST', '/api/remote/host/cloudflare/set-up', handleRemoteCloudflareSetUp),
  mainRoute('POST', '/api/remote/host/cloudflare/token', handleRemoteCloudflareToken),
  mainRoute('POST', '/api/remote/host/cloudflare/sign-in', handleRemoteCloudflareSignIn),
  mainRoute('POST', '/api/remote/host/cloudflare/retry', handleRemoteCloudflareRetry),
  mainRoute('POST', '/api/remote/host/cloudflare/pick-account', handleRemoteCloudflarePickAccount),
  mainRoute('POST', '/api/remote/host/cloudflare/cancel', handleRemoteCloudflareCancel),
  mainRoute('DELETE', '/api/remote/host/cloudflare', handleRemoteCloudflareTurnOff),
  mainRoute('GET', '/api/remote/host/cloudflare/address', handleRemoteCloudflareAddress),
];
