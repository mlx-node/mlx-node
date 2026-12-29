/**
 * The dashboard runtime: everything the API needs to answer a call, with no
 * transport attached.
 *
 * It spans TWO threads. This one owns the download manager, the rescan timer and
 * whatever transport is attached (`server.ts`'s HTTP adapter, or the Electron
 * MessagePort bridge). A `node:worker_threads` worker owns the SQLite index, the
 * serialized incremental ingest, and every route whose handler does synchronous
 * work. `node:sqlite` and drizzle are synchronous, so with everything on one
 * thread a single heavy query froze download progress for its whole duration
 * (measured: a trivial RPC issued during a 1.5 s synchronous call waited
 * 1449 ms), delayed a cancel click from even being RECEIVED, and false-positived
 * the supervisor's per-RPC timeouts.
 *
 * Which side answers a route is declared on the route itself (`routes.ts`), not
 * decided here.
 */

import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { statfs } from 'node:fs/promises';
import { homedir, totalmem } from 'node:os';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { probeAgentInstall } from '@mlx-node/agent/binary';
import type { CatalogGpuInfo } from '@mlx-node/agent/catalog';
import { agentConfigDir } from '@mlx-node/agent/paths';
import { readDesktopEndpoint } from '@mlx-node/server/host/desktop-endpoint';

import type { SessionDetailResponse } from './agent-sessions/types.js';
import { queryInt, type EngineAction, type IngestSummary, type MainApiContext } from './api/context.js';
import { dispatchMain, isApiPath, routePatternFor, splitSegments } from './api/dispatch.js';
import { failure, toFailure, type ApiResponse } from './api/errors.js';
import type { ContextCallsResponse } from './api/handlers/context-calls.js';
import {
  EXPORT_CHECK_TEXT_ROUTE,
  EXPORT_SAVE_ROUTE,
  EXPORT_SCAN_ROUTE,
  readExportSaveBody,
} from './api/handlers/export.js';
import { probeHostGpu } from './api/handlers/host.js';
import type { RemoteControlHandler } from './api/handlers/remote.js';
import { answerPromptPictures, PERSONAL_SESSION_ROUTE, PROMPT_PICTURES_ROUTE } from './api/handlers/sessions.js';
import { MAX_BUCKETS, runtimeBucketSql } from './api/sql.js';
import { AppUpdateFeed, readAppUpdateState, type AppUpdateAction } from './app-update.js';
import { launchFromProbe, type HostTimings } from './chat/agent/agent-host.js';
import type { EndpointReader } from './chat/agent/endpoint.js';
import { EngineRefresh } from './chat/agent/engine-refresh.js';
import { needsLoginPath, resolveLoginPath } from './chat/agent/login-path.js';
import type { AllowedRoot } from './chat/agent/roots.js';
import { createMessage } from './chat/agent/select-model.js';
import { BrowserService } from './chat/browser-host/service.js';
import type { BrowserControl } from './chat/browser/main-wire.js';
import { GithubAccountService } from './chat/github-account/service.js';
import { readGoogleClient, type GoogleClient } from './chat/gmail-account/oauth.js';
import { KeyringGmailSecretStore, type GmailSecretStore } from './chat/gmail-account/secrets.js';
import { GmailService } from './chat/gmail-account/service.js';
import { defaultChatDbPath } from './chat/imessage-account/chatdb.js';
import type { ExecFileFn } from './chat/imessage-account/permissions.js';
import { IMessageService } from './chat/imessage-account/service.js';
import { chatPaths, defaultChatRoot, personalPaths } from './chat/paths.js';
import { KeyringSecretStore, type SecretStore } from './chat/providers/secrets.js';
import { ProvidersService } from './chat/providers/service.js';
import type { ProviderId } from './chat/providers/types.js';
import { redactDeep, redactEntry } from './chat/redact.js';
import { noBody } from './chat/route-input.js';
import { ChatService, type EngineHost, webServerScript, type AgentResolution } from './chat/service.js';
import type { AppEnd, ChatHostEvent, ConversationEvent } from './chat/types.js';
import type { GenuiModule } from './chat/ui/types.js';
import { UserSkillsService, type UserSkillsServiceOptions } from './chat/user-skills/service.js';
import type { GitDeps } from './chat/work-git.js';
import type { CodingAgentsOptions } from './coding-agents.js';
import { CodingAgentsService } from './coding-agents.js';
import { DownloadManager, type DownloadEvent } from './download.js';
import { exportHostInput, exportKeys } from './export/host.js';
import { checkModel, ModelChecks } from './export/model-check.js';
import { hostNames, type ScrubSystem } from './export/scrub.js';
import { GithubService, type GithubDeps } from './github/service.js';
import { ImagesService } from './images/service.js';
import type { ImagesEvent } from './images/types.js';
import { createLiveWatcher, type LiveEvent, type LiveWatcher, type RuntimeLive } from './live.js';
import { defaultModelsDir } from './models.js';
import { NoticeTracker, type WatchOrigin } from './notices/tracker.js';
import type { NoticeEvent } from './notices/types.js';
import { AccountStore } from './onepassword/accounts.js';
import { AgentLogins } from './onepassword/agent-logins.js';
import { PasswordBookService } from './onepassword/book-service.js';
import { PeekService } from './onepassword/peek-service.js';
import type { PeekKept, PeekRequest } from './onepassword/peek-types.js';
import { type AccountList, OnePasswordService, type OnePasswordDeps } from './onepassword/service.js';
import type { OnePasswordHelperRequest } from './onepassword/types.js';
import {
  dashboardDbPath,
  desktopSupervisorStatePath,
  metricsContextDir,
  metricsRuntimeDir,
  metricsTraceDir,
  systemOneHistoryPath,
} from './paths.js';
import { closePersonal, createPersonal, openPersonal, type PersonalTests } from './personal/app.js';
import type { PersonalMainPort } from './personal/ports.js';
import type { PersonalService } from './personal/service.js';
import { createRemoteFeed } from './remote/feed.js';
import type { ManagedHostInfo, RemoteState } from './remote/types.js';
import type { ChatScope } from './rpc/protocol.js';
import { SystemOneService, type SystemOneJobSnapshot } from './systemone.js';
import { WhatsNewStore } from './whats-new.js';
import { startDbWorker, type DbWorkerLifecycle, type WorkerQueue } from './worker/client.js';
import { startInProcessDbWorker } from './worker/in-process.js';

/** Incremental rescan cadence while the runtime is alive. */
const INGEST_INTERVAL_MS = 30_000;
/** Minimum gap between on-demand ingests triggered by remote `GET /api/runtime/series` calls. */
const LOCAL_SERIES_INGEST_MIN_INTERVAL_MS = 1_000;
/** Default budget for one shutdown step before the worker is terminated. */
const DEFAULT_SHUTDOWN_TIMEOUT_MS = 5_000;
const RUNTIME_LIVE_ROUTE = 'GET /api/runtime/live';
const DELETE_MODEL_ROUTE = 'DELETE /api/models/:name';
const RUNTIME_SERIES_ROUTE = 'GET /api/runtime/series';

function validateRuntimeSeriesQuery(
  searchParams: URLSearchParams,
): { ok: true; from: number; to: number; bucketMs: number } | { ok: false; response: ApiResponse } {
  const from = queryInt(searchParams, 'from');
  const to = queryInt(searchParams, 'to');
  const bucketMs = queryInt(searchParams, 'bucketMs');
  if (from === null || to === null || bucketMs === null) {
    return { ok: false, response: failure('E_BAD_REQUEST', 'from, to and bucketMs are required') };
  }
  if (from > to) return { ok: false, response: failure('E_BAD_REQUEST', 'from must not be after to') };
  runtimeBucketSql(bucketMs);
  if ((to - from) / bucketMs > MAX_BUCKETS) {
    return { ok: false, response: failure('E_BAD_REQUEST', `The range spans more than ${MAX_BUCKETS} buckets`) };
  }
  return { ok: true, from, to, bucketMs };
}

function isRuntimeLiveBody(value: unknown): value is RuntimeLive {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const body = value as Record<string, unknown>;
  return (
    typeof body.now === 'number' &&
    Number.isFinite(body.now) &&
    typeof body.status === 'string' &&
    Array.isArray(body.processes)
  );
}

/** The least time between two questions to a computer that did not say what it has. */
const REMOTE_HOST_RETRY_MS = 10_000;
/** Minimum time before retrying a failed or empty local host GPU probe. */
export const HOST_GPU_RETRY_MS = 5_000;

export interface HostGpuCacheOptions {
  /** Backoff cooldown after a failed or empty probe (ms). Default {@link HOST_GPU_RETRY_MS}. */
  retryDelayMs?: number;
  /** Monotonic clock in ms. Default `performance.now`. */
  now?: () => number;
  /** Stops future probe retries once aborted (e.g. during runtime shutdown). */
  signal?: AbortSignal;
}

/**
 * Caches successful host GPU probes permanently, deduplicates concurrent in-flight probes,
 * and retries failed or `undefined` probes after a bounded cooldown so transient probe
 * failures recover without hammering the child probe on every request.
 */
export function createHostGpuCache(
  probe: () => Promise<CatalogGpuInfo | undefined>,
  options: HostGpuCacheOptions = {},
): () => Promise<CatalogGpuInfo | undefined> {
  const retryDelayMs = options.retryDelayMs ?? HOST_GPU_RETRY_MS;
  const now = options.now ?? (() => performance.now());
  const { signal } = options;
  let cached: CatalogGpuInfo | undefined;
  let inFlight: Promise<CatalogGpuInfo | undefined> | undefined;
  let retryAfter: number | undefined;

  return (): Promise<CatalogGpuInfo | undefined> => {
    if (cached !== undefined) return Promise.resolve(cached);
    if (inFlight !== undefined) return inFlight;
    if (signal?.aborted) return Promise.resolve(undefined);
    if (retryAfter !== undefined && now() < retryAfter) return Promise.resolve(undefined);

    let pending: Promise<CatalogGpuInfo | undefined>;
    try {
      pending = Promise.resolve(probe());
    } catch {
      retryAfter = now() + retryDelayMs;
      return Promise.resolve(undefined);
    }

    const wrapped: Promise<CatalogGpuInfo | undefined> = pending.then(
      (gpu) => {
        if (inFlight === wrapped) inFlight = undefined;
        if (gpu !== undefined) {
          cached = gpu;
          retryAfter = undefined;
          return gpu;
        }
        retryAfter = now() + retryDelayMs;
        return undefined;
      },
      () => {
        if (inFlight === wrapped) inFlight = undefined;
        retryAfter = now() + retryDelayMs;
        return undefined;
      },
    );
    inFlight = wrapped;
    return wrapped;
  };
}

function engineSourceKey(active: RemoteState['active']): string {
  return active.mode === 'remote-engine' ? `remote-engine:${active.hostId ?? ''}:${active.status}` : active.mode;
}

export type RuntimeLifecycleEvent = DbWorkerLifecycle;

/** Chat and Work. Tests and the dev harness set the agent command, the root and the endpoint reader. */
export interface ChatRuntimeOptions {
  /** App data folder. Default `~/.mlx-node/chat`. */
  root?: string;
  /** The server's per-session prompt size files. Default `~/.mlx-node/metrics/context`. */
  contextSizes?: string;
  /** The inference endpoint. Default: `~/.mlx-node/desktop/inference.json`. */
  readEndpoint?: EndpointReader;
  /** The size on disk of a model path. Default: the files on disk. The dev harness passes fixture sizes. */
  modelSize?: (path: string) => Promise<number | null>;
  /**
   * Replaces the agent binary and its version check (the scripted fake agent). `tag`: the release its launch reports
   * (default none, as an unreleased build).
   */
  agentCommand?: { command: string; args: string[]; env?: Record<string, string>; tag?: string };
  /** What the agent runs the web tool server with. Default: this process's executable. */
  node?: { command: string };
  /** Where provider keys are kept. Default: the macOS Keychain. Tests and the dev harness pass a memory store. */
  secrets?: SecretStore;
  /** Provider origins for key checks. Default: the fixed provider hosts. The dev harness passes loopback fakes. */
  providerBaseUrls?: Partial<Record<ProviderId, string>>;
  /**
   * Gmail. `client`: the Google client; default from `PORTATO_GOOGLE_CLIENT_ID` / `PORTATO_GOOGLE_CLIENT_SECRET` of
   * this process (null: Gmail is unavailable). `secrets`: default the Keychain. `oauthBase` / `gmailBase` / `fetch`:
   * tests pass loopback fakes.
   */
  gmail?: {
    client?: GoogleClient | null;
    secrets?: GmailSecretStore;
    oauthBase?: string;
    gmailBase?: string;
    fetch?: typeof fetch;
  };
  /**
   * iMessage. Tests pass a fake `platform`, `chatDb`, `execFile`, `now`, or polling timings so macOS TCC and
   * `chat.db` sync never touch the host machine.
   */
  imessage?: {
    platform?: NodeJS.Platform;
    chatDb?: string;
    execFile?: ExecFileFn;
    now?: () => number;
    syncDebounceMs?: number;
    fallbackSweepMs?: number;
    rateLimitPerMinute?: number;
    rateLimitPerHour?: number;
  };
  /** Runs `mlx agent update` for the install action. */
  installAgent?: () => Promise<void>;
  /** Work: the user's home. */
  homeDir?: string;
  /** Work: the environment the agent inherits. Default: this process's. Tests and the dev harness pass a throwaway home. */
  baseEnv?: NodeJS.ProcessEnv;
  /** Work: the shell asked for the login `PATH` in the app. Default: the user record's. Tests pass a fake. */
  loginShell?: string;
  /** Work: the temp roots Auto covers. Default: `/tmp` when the resolver accepts it. Tests pass `[]` or a throwaway root. */
  tempRoots?: readonly AllowedRoot[];
  /** With no window attached for this long, open Work requests are denied. */
  pageGoneMs?: number;
  timings?: Partial<HostTimings>;
  createBudgetMs?: number;
  flushMs?: number;
  stateCoalesceMs?: number;
  /** How earlier Control Panel lives ended, read from MAIN's ledger at start. */
  appEnds?: Promise<readonly AppEnd[]>;
  /** Called when a turn starts or ends, so the process can tell MAIN at once. */
  onBusyChange?: () => void;
  /** Tests: how the Work branch tray finds and runs git. */
  gitDeps?: Partial<GitDeps>;
  /** Tests: the clock of the conversations and of Personal, and the web of its monitors. */
  personal?: PersonalTests;
}

export interface DashboardRuntimeOptions {
  prepareDelegation?: CodingAgentsOptions['prepareCommand'];
  dbPath?: string;
  modelsDir?: string;
  tracesDir?: string;
  /** Inference runtime series and live heartbeats. Default: `runtime` beside `tracesDir`, else `metricsRuntimeDir()`. */
  runtimeDir?: string;
  /** Desktop supervisor state file. Default `desktopSupervisorStatePath()`. */
  supervisorPath?: string;
  /** Desktop supervisor trace/log folder (where `inference-<generation>.native-errors.log` lives). */
  traceDir?: string;
  /** Direct override/test hook resolving the native error log file path for debug exports. */
  nativeErrorFile?: () => string | null;
  cacheRoot?: string;
  /** The model caches root. Default `~/.cache/mlx-node/prefix-cache`. */
  prefixCacheRoot?: string;
  /**
   * The shared desktop inference settings file read and written by
   * `/api/cache/disk-limit`. Default `~/.mlx-node/desktop/inference-settings.json`
   * (the same file the desktop sidecar reads at startup).
   */
  inferenceSettingsPath?: string;
  /** mlx-agent (`mlx agent`) config home: the Sessions API and `GROK_HOME` of the Work agent. Default `agentConfigDir()`. */
  agentHome?: string;
  /**
   * Override the database worker's entry module. Packaging needs this: under
   * Electron the worker must load from an unpacked path outside the asar archive.
   */
  workerUrl?: URL | string;
  /**
   * Run the database worker in-process instead of spawning a worker thread.
   * Intended for API tests that spin up many isolated runtimes; production always
   * uses the default (`false`, dedicated worker thread).
   */
  inProcessWorker?: boolean;
  /**
   * How long each shutdown step waits for the worker before it is terminated
   * outright. A supervisor with its own quit deadline (Electron's `before-quit`)
   * should set this below that deadline.
   */
  shutdownTimeoutMs?: number;
  /** One database worker call's deadline before it is withdrawn. Default 60 s. */
  workerRequestTimeoutMs?: number;
  /** Periodic rescan cadence. Default 30 s. */
  ingestIntervalMs?: number;
  /** Worker lifecycle notifications, for a supervisor that must react to a dead worker. */
  onLifecycle?: (event: RuntimeLifecycleEvent) => void;
  /** Where coding-agent instruction files are looked up. Tests and the dev harness pass a sandbox. */
  codingAgents?: Pick<CodingAgentsOptions, 'home' | 'env'>;
  chat?: ChatRuntimeOptions;
  /**
   * Loads the generated UI engine: the entries pass `() => import('@mlx-node/genui')`, so this module has no edge to
   * the addon. Without it views draw as code.
   */
  genui?: () => Promise<GenuiModule>;
  /** System One history file override (tests / dev harness). Default `~/.mlx-node/desktop/systemone-history.json`. */
  systemOneHistoryPath?: string;
  /** The Images page's pictures folder (tests / dev harness). Default `~/.mlx-node/images`. */
  imagesDir?: string;
  /** How a cleanup and the Images page move an entry to the Trash. Default `/usr/bin/trash`; tests and the dev harness pass a fake. */
  moveToTrash?: (path: string) => Promise<void>;
  /** Host GPU capability probe for `GET /api/host` (tests / dev harness). Default: out-of-process probe on non-darwin hosts. */
  probeHostGpu?: () => Promise<CatalogGpuInfo | undefined>;
  /** Tests: how the GitHub routes run `gh`, fetch, read `hosts.yml`, and their clock. Default: the real `gh` with Work's env and `PATH`, Node's `fetch`. */
  github?: Partial<GithubDeps>;
  /** The desktop app's engine Start / Stop. Without it `POST /api/engine/*` answers 503 and the Engine page shows no button. */
  engineControl?: (action: EngineAction) => void;
  /** What the person should know while they look elsewhere, for MAIN's notifications (docs/notifications.md). */
  noticeControl?: (event: NoticeEvent) => void;
  /** MAIN's side of Personal: the menu bar, the buttons of a notification, sleep and power. */
  personal?: PersonalMainPort;
  /** The window's app update actions, for MAIN. Without it `POST /api/app/update` answers 503. */
  appUpdateControl?: (action: AppUpdateAction) => void;
  /**
   * What's new after an update. `path`: the last seen version, default `desktop/whats-new.json` beside the database
   * (none for an in-memory one). `version`: the running app version, default this package's. `earlierData`: whether app
   * data was there before this start, default whether the database file existed.
   */
  whatsNew?: { path?: string; version?: string; earlierData?: boolean };
  /** Where Export for debug saves its zip. Default `Downloads` in the Work home. Tests and the dev harness pass a temp folder. */
  exportDir?: string;
  /** Tests: this computer's names as Export for debug replaces them. Default: the real ones, with the Work home. */
  exportNames?: Partial<ScrubSystem>;
  /** Shows a saved export or picture in Finder, through MAIN. Without it the reveal routes answer 503 and the export sheet hides the button. */
  revealControl?: (path: string) => void;
  /**
   * Gmail's sign-in, through MAIN: open the Google page in the system browser, and bring the window to the front when
   * it is done. Without it the reply says `opened: false` and the page opens the link itself.
   */
  gmailControl?: (message: { action: 'open'; url: string } | { action: 'focus' }) => void;
  /**
   * iMessage's setup, through MAIN: open one of the three macOS System Settings privacy panes, and bring the window
   * to the front. Without it, `openPermissionPane` falls back to `/usr/bin/open` on macOS.
   */
  imessageControl?: (message: { action: 'open'; url: string } | { action: 'focus' }) => void;
  /** Remote access control handler in MAIN. Without it mutating `/api/remote/*` routes answer 503. */
  remoteControl?: RemoteControlHandler;
  /** MAIN's agent tabs in Peek. Without it Chat and Work sessions get no `mlx_browser` server. */
  browserControl?: BrowserControl;
  /**
   * The 1Password helper, through MAIN: one call, one reply. `signal` aborting tells MAIN nobody waits for it, which
   * drops a `resolve-key` the helper has not started. Without it the 1Password row still finds the app, and Connect
   * answers 503.
   */
  onePasswordControl?: (request: OnePasswordHelperRequest, signal?: AbortSignal) => Promise<unknown>;
  /** MAIN's Peek sign-in coordinator: one call, one reply. Without it Peek fills nothing and its routes answer 503. */
  peekControl?: (request: PeekRequest) => Promise<unknown>;
  /** Tells MAIN the Password book is done with a login MAIN said 1Password saved; see `PeekServiceDeps.kept`. */
  peekKept?: (place: PeekKept) => void;
  /** Tests: the 1Password detection, `op`, the clock and the waits. */
  onePassword?: Partial<Omit<OnePasswordDeps, 'storePath' | 'control' | 'onRemove'>>;
  /** Tests: overrides for the user & project skills installer service (`runAgent`, `allowFileProtocol`, clock, TTL). */
  userSkills?: Partial<
    Pick<
      UserSkillsServiceOptions,
      | 'runAgent'
      | 'allowFileProtocol'
      | 'gitDeps'
      | 'now'
      | 'planTtlMs'
      | 'platform'
      | 'resolveAgent'
      | 'systemConfigDir'
      | 'claudeManagedSettingsPath'
    >
  >;
}

/** One API call, addressed the way `fetch` would address it. */
export interface ApiCall {
  method: string;
  /** Path, optionally with a query string (`/api/models?limit=1`). */
  path: string;
  /** Already-parsed payload; omit when the call carries none. */
  body?: unknown;
  /** Set instead of {@link body} when the transport could not parse the payload. */
  bodyError?: string;
}

export interface DashboardRuntime {
  readonly modelsDir: string;
  readonly tracesDir: string;
  readonly runtimeDir: string;
  readonly cacheRoot: string | undefined;
  readonly prefixCacheRoot: string | undefined;
  readonly agentHome: string;
  /**
   * What THIS thread owns, for a transport that dispatches its own main-thread
   * routes. The database is deliberately absent — it lives on the worker and is
   * reachable only through {@link call}.
   */
  readonly context: MainApiContext;
  /**
   * Answer one API call. Never rejects for an API failure — see `ApiResponse`.
   * An optional signal withdraws worker work that has not started yet; a handler
   * already running is allowed to finish rather than being interrupted halfway
   * through a mutation.
   */
  call(call: ApiCall, signal?: AbortSignal): Promise<ApiResponse>;
  /**
   * Answer one API call a paired Remote Control peer sent (`remote/scope.ts`): only this host's local telemetry and
   * SQLite database (any active `remote-engine` override ignored), and every main-thread handler sees `ApiRequest.peer`.
   */
  callPeer(call: ApiCall, signal?: AbortSignal): Promise<ApiResponse>;
  /** Subscribe to a download job's progress events; returns the unsubscribe. */
  subscribe(jobId: string, listener: (event: DownloadEvent) => void): () => void;
  /**
   * Subscribe to live engine state and data-change events. The files are polled
   * only while at least one listener is attached. Returns the unsubscribe.
   */
  watchLive(listener: (event: LiveEvent) => void): () => void;
  /**
   * Subscribe to this host's local-only live engine state and data-change events
   * (ignoring any active `remote-engine` override). Used for incoming remote peers.
   */
  watchLocalLive(listener: (event: LiveEvent) => void): () => void;
  /**
   * Open a Chat stream: the host state, or one conversation. `origin`: whose screen reads it, by default this
   * device's. Returns the unsubscribe.
   */
  watchChat(
    scope: ChatScope,
    send: (event: ChatHostEvent | ConversationEvent) => void,
    origin?: WatchOrigin,
  ): () => void;
  /** Subscribe to a System One job's status/result updates. Returns the unsubscribe. */
  watchSystemOne(jobId: string, listener: (event: SystemOneJobSnapshot) => void): () => void;
  /** Subscribe to the Images page's runs and pictures, what is there now first. Returns the unsubscribe. */
  watchImages(listener: (event: ImagesEvent) => void): () => void;
  /**
   * Keep MAIN's app update state: answered by `GET /api/app/update` and pushed to every live watch. False, and nothing
   * kept, when `state` is not a valid state.
   */
  setAppUpdate(state: unknown): boolean;
  /**
   * Keep MAIN's remote access state: answered by `GET /api/remote/state` fallback and pushed to every live watch.
   * False, and nothing kept, when `state` is not a valid `RemoteState`.
   */
  setRemoteState(state: unknown): boolean;
  /**
   * Puts in the Password book the Saves and Makes 1Password finished whose login no Control Panel's book took, as MAIN
   * kept them (`{account, saved}` each); one it cannot read is skipped.
   */
  addPeekSaves(saves: readonly unknown[]): Promise<void>;
  /** The conversations with a turn running, both modes. Synchronous: no worker, no fs. */
  busyConversations(): string[];
  /** The running turns a close would stop: those not already stopping for another cause. Synchronous. */
  closingConversations(): string[];
  /** The database worker's queue right now, or null when nothing waits. Synchronous. */
  workerQueue(): WorkerQueue | null;
  /** Run (and await) an incremental rescan, serialized with every other ingest. */
  ingestNow(): Promise<IngestSummary>;
  /**
   * Stop the periodic rescan, drain in-flight downloads and await any in-flight
   * ingest — everything that must finish while the database is still open.
   * Idempotent; `close()` calls it for you. Rejects if the database worker cannot
   * confirm that its ingest chain reached a fixpoint within the shutdown budget.
   */
  drain(): Promise<void>;
  /**
   * {@link drain}, then close the SQLite handle and end the worker. Idempotent.
   * A drain failure is reported only after the bounded worker teardown still runs.
   */
  close(): Promise<void>;
}

/**
 * The shipped worker entry, or the source-run bootstrap when there is no build
 * beside us (vitest, `oxnode scripts/dev-dashboard.ts`). Checking for the built
 * file rather than sniffing the environment keeps a real `dist` authoritative —
 * a stale build can never be silently papered over by the `.ts`.
 */
function dashboardVersion(): string {
  try {
    const manifest = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')) as {
      version?: unknown;
    };
    return typeof manifest.version === 'string' ? manifest.version : '0.0.0';
  } catch {
    return '0.0.0';
  }
}

/**
 * What the agent runs the web tool server with: in the desktop app the app executable (as Node, through
 * `ELECTRON_RUN_AS_NODE` in the server env), named by the `MLX_DESKTOP_CLI` the app hands this process; else this
 * process's own executable.
 */
function webServerCommand(): string {
  const raw = process.env.MLX_DESKTOP_CLI;
  if (raw === undefined || raw === '') return process.execPath;
  try {
    const config = JSON.parse(raw) as { executable?: unknown };
    if (typeof config.executable === 'string' && isAbsolute(config.executable)) return config.executable;
  } catch {
    // Not the app's launcher config: fall back to this process.
  }
  return process.execPath;
}

function resolveAgent(command: ChatRuntimeOptions['agentCommand']): AgentResolution {
  if (command !== undefined) {
    const { tag = null, ...launch } = command;
    return {
      launch: { ...launch, source: 'test', tag, versionVerified: tag !== null },
      source: 'test',
      tag,
    };
  }
  try {
    const probe = probeAgentInstall();
    return { launch: launchFromProbe(probe), source: probe.source, tag: probe.effectiveTag ?? null };
  } catch {
    return { launch: { failure: 'agent-missing' }, source: 'none', tag: null };
  }
}

/**
 * The worker routes that send session text: the worker holds no needles, and a Work transcript may hold a provider
 * key or the inference token that a command printed. `detail` carries a transcript.
 */
function sessionTextRoute(pathname: string): 'detail' | 'other' | null {
  const s = splitSegments(pathname);
  if (s[0] !== 'api') return null;
  if (s[1] === 'chat') return s.length === 3 && s[2] === 'conversations' ? 'other' : null;
  if (s[1] !== 'sessions') return null;
  if (s.length === 2) return 'other';
  if (s.length === 3) return 'detail';
  return s.length === 4 && s[3] === 'timeline' ? 'other' : null;
}

function redactSessionText(body: unknown, detail: boolean, needles: readonly string[]): unknown {
  if (needles.length === 0) return body;
  if (!detail) return redactDeep(body, needles);
  const { transcript, ...rest } = body as SessionDetailResponse;
  return { ...redactDeep(rest, needles), transcript: transcript.map((entry) => redactEntry(entry, needles)) };
}

function defaultWorkerUrl(): URL {
  const built = new URL('./worker/db-worker.js', import.meta.url);
  return existsSync(fileURLToPath(built)) ? built : new URL('./worker/ts-bootstrap.ts', import.meta.url);
}

export function createDashboardRuntime(opts: DashboardRuntimeOptions = {}): DashboardRuntime {
  const dbPath = opts.dbPath ?? dashboardDbPath();
  const modelsDir = opts.modelsDir ?? defaultModelsDir();
  const tracesDir = opts.tracesDir ?? metricsTraceDir();
  const runtimeDir =
    opts.runtimeDir ?? (opts.tracesDir !== undefined ? join(dirname(tracesDir), 'runtime') : metricsRuntimeDir());
  const cacheRoot = opts.cacheRoot;
  const prefixCacheRoot = opts.prefixCacheRoot;
  const inferenceSettingsPath = opts.inferenceSettingsPath;
  // Absolute: the resume command `cd`s into the session cwd before setting
  // MLX_AGENT_HOME, and the Work agent runs in its own folder, so a relative home would point elsewhere.
  const agentHome = resolve(opts.agentHome ?? agentConfigDir());
  const chatOpts = opts.chat ?? {};
  const paths = chatPaths(resolve(chatOpts.root ?? defaultChatRoot()));

  // Read before the worker creates the database: an existing one is the proof of an earlier start of the app.
  const dbExisted = dbPath !== ':memory:' && existsSync(dbPath);
  const appVersion = opts.whatsNew?.version ?? dashboardVersion();
  const whatsNew = new WhatsNewStore({
    path: opts.whatsNew?.path ?? (dbPath === ':memory:' ? null : join(dirname(dbPath), 'desktop', 'whats-new.json')),
    current: appVersion,
    earlierData: opts.whatsNew?.earlierData ?? dbExisted,
  });
  void whatsNew.start();

  // Kept on this thread: one `mkdir` at construction is not the blocking problem,
  // and an unwritable location stays a synchronous, actionable throw from the
  // factory instead of an asynchronous worker death.
  if (dbPath !== ':memory:') {
    mkdirSync(dirname(dbPath), { recursive: true });
  }

  // Spawning is asynchronous but `new Worker` is not, and messages queue on the
  // port until the thread is up — so the factory stays synchronous and no caller
  // has to await readiness.
  const workerBoot = {
    onLifecycle: opts.onLifecycle ?? ((): void => {}),
    dbPath,
    modelsDir,
    tracesDir,
    runtimeDir,
    cacheRoot,
    prefixCacheRoot,
    agentHome,
    chatAgentHome: paths.chatAgent,
    personalAgentHome: personalPaths(paths).chatAgent,
    chatIndexPath: paths.conversations,
    scratchFolders: paths.scratchFolders,
    browserShotsDir: paths.browserShots,
    contextSizesDir:
      chatOpts.contextSizes ??
      (opts.tracesDir !== undefined ? join(dirname(tracesDir), 'context') : metricsContextDir()),
    exportDir: opts.exportDir ?? join(chatOpts.homeDir ?? homedir(), 'Downloads'),
  };
  const worker = opts.inProcessWorker
    ? startInProcessDbWorker(workerBoot)
    : startDbWorker({
        workerUrl: opts.workerUrl ?? defaultWorkerUrl(),
        shutdownTimeoutMs: opts.shutdownTimeoutMs ?? DEFAULT_SHUTDOWN_TIMEOUT_MS,
        ...(opts.workerRequestTimeoutMs === undefined ? {} : { requestTimeoutMs: opts.workerRequestTimeoutMs }),
        ...workerBoot,
      });
  const notices = new NoticeTracker({ emit: (event) => opts.noticeControl?.(event) });
  // Made below, over what it uses; the parts before it tell it of the user's work.
  let personal: PersonalService | null = null;
  const downloads = new DownloadManager({
    modelsDir,
    // Made below; a job cannot end before this factory returns.
    onInstalled: () => engineRefresh.changed(),
    onEnded: (end) => notices.downloadEnded(end),
    ...(opts.moveToTrash === undefined ? {} : { moveToTrash: opts.moveToTrash }),
  });

  const codingAgents = new CodingAgentsService({
    ...opts.codingAgents,
    prepareCommand: opts.prepareDelegation,
    listModels: async () => {
      const response = await worker.call({ method: 'GET', path: '/api/coding-agents/models' });
      if (!response.ok) throw new Error(response.message);
      return (response.body as { models: { name: string }[] }).models.map((model) => model.name);
    },
  });
  const supervisorPath = opts.supervisorPath ?? desktopSupervisorStatePath();
  const remoteFeed = createRemoteFeed();
  const isRemoteEngineActive = (): boolean => remoteFeed.current()?.active.mode === 'remote-engine';
  const offlineRemoteRuntimeLive = (nowMs: number): RuntimeLive => ({
    now: nowMs,
    status: remoteFeed.current()?.active.status === 'connecting' ? 'starting' : 'unresponsive',
    supervisor: null,
    processes: [],
  });
  let localLive: LiveWatcher | null = null;
  let watcherIngest: {
    promise: Promise<IngestSummary>;
    callers: Set<'live' | 'localLive'>;
  } | null = null;
  const runWatcherIngest = (source: 'live' | 'localLive'): Promise<IngestSummary> => {
    if (watcherIngest !== null) {
      watcherIngest.callers.add(source);
      return watcherIngest.promise;
    }
    const callers = new Set<'live' | 'localLive'>([source]);
    const entry = {
      callers,
      promise: worker
        .ingest()
        .then((summary) => {
          // Each calling watcher emits via its own `reportIngest(summary)`; notify only the sibling not awaiting this pass.
          if (!callers.has('live')) live.notifyIngested(summary);
          if (!callers.has('localLive')) localLive?.notifyIngested(summary);
          return summary;
        })
        .finally(() => {
          if (watcherIngest === entry) watcherIngest = null;
        }),
    };
    watcherIngest = entry;
    return entry.promise;
  };
  const live = createLiveWatcher({
    runtimeDir,
    supervisorPath,
    ingest: () => runWatcherIngest('live'),
    readExternal: async (): Promise<RuntimeLive | null> => {
      if (!isRemoteEngineActive() || opts.remoteControl === undefined) return null;
      const hostId = remoteFeed.current()?.active.hostId ?? undefined;
      const expectedHostId = hostId || undefined;
      try {
        const res = await opts.remoteControl({
          action: 'remote-engine-live',
          ...(expectedHostId !== undefined ? { hostId: expectedHostId } : {}),
        });
        const currentActive = remoteFeed.current()?.active;
        if (currentActive?.mode !== 'remote-engine') return null;
        if (expectedHostId !== undefined && currentActive.hostId !== expectedHostId) {
          return { now: Date.now(), status: 'starting', supervisor: null, processes: [] };
        }
        if (!res.ok && res.code === 'E_CONFLICT') {
          return { now: Date.now(), status: 'starting', supervisor: null, processes: [] };
        }
        if (res.ok && isRuntimeLiveBody(res.body)) return res.body;
      } catch {
        const currentActive = remoteFeed.current()?.active;
        if (currentActive?.mode !== 'remote-engine') return null;
        if (expectedHostId !== undefined && currentActive.hostId !== expectedHostId) {
          return { now: Date.now(), status: 'starting', supervisor: null, processes: [] };
        }
      }
      return offlineRemoteRuntimeLive(Date.now());
    },
  });
  const localReadLive: LiveWatcher = {
    ...live,
    readNow: () => live.readLocalNow(),
  };
  const ensureLocalLive = (): LiveWatcher => {
    localLive ??= createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: () => runWatcherIngest('localLive'),
    });
    return localLive;
  };
  const notifyIngested = (summary: IngestSummary): void => {
    live.notifyIngested(summary);
    localLive?.notifyIngested(summary);
  };
  let localSeriesIngestPromise: Promise<void> | null = null;
  let lastLocalSeriesIngestAt = 0;
  const refreshLocalSeriesIngest = (): Promise<void> => {
    if (localSeriesIngestPromise !== null) return localSeriesIngestPromise;
    if (Date.now() - lastLocalSeriesIngestAt < LOCAL_SERIES_INGEST_MIN_INTERVAL_MS) {
      return Promise.resolve();
    }
    const run = worker
      .ingest()
      .then(notifyIngested)
      .catch(() => undefined)
      .finally(() => {
        lastLocalSeriesIngestAt = Date.now();
        if (localSeriesIngestPromise === run) localSeriesIngestPromise = null;
      });
    localSeriesIngestPromise = run;
    return run;
  };
  let prevEngineSourceKey = 'local';
  let prevWasRemoteEngine = false;
  const stopRemoteEngineWatch = remoteFeed.subscribe((state) => {
    const nextKey = engineSourceKey(state.active);
    const nextIsRemoteEngine = state.active.mode === 'remote-engine';
    if (nextKey !== prevEngineSourceKey && (prevWasRemoteEngine || nextIsRemoteEngine)) {
      live.invalidate();
    }
    if (nextKey !== prevEngineSourceKey) personal?.engineChanged();
    prevEngineSourceKey = nextKey;
    prevWasRemoteEngine = nextIsRemoteEngine;
  });
  const workBase = chatOpts.baseEnv ?? process.env;
  const workHome = chatOpts.homeDir ?? homedir();
  const workLoginPath = needsLoginPath(workBase)
    ? resolveLoginPath({ base: workBase, home: workHome, shell: chatOpts.loginShell })
    : undefined;
  // One account list for both: the book reads the accounts Remove changes.
  const onePasswordAccounts = opts.onePassword?.accounts ?? new AccountStore(paths.onePassword);
  const passwordBook = new PasswordBookService({
    storePath: paths.passwordBook,
    control: opts.onePasswordControl,
    accounts: () => onePasswordAccounts.list(),
    onKeysChanged: (added) => void providers.linksChanged(added?.kind === 'provider' ? added.provider : null),
    remoteControl: opts.remoteControl,
  });
  // The Password book is the one record of a server's token link: on the first state and on each change of the saved
  // servers or their links, it drops the key of a forgotten server, sends MAIN a link it missed, and clears in MAIN a
  // link no key names.
  let savedHostLinks: string | null = null;
  const stopSavedHostsWatch = remoteFeed.subscribe((state) => {
    if (!state.available) return;
    const hosts = state.savedHosts.map(({ hostId, kind, tokenLink }) => ({ hostId, kind, tokenLink }));
    const seen = JSON.stringify(hosts);
    if (seen === savedHostLinks) return;
    savedHostLinks = seen;
    void passwordBook.keepHosts(hosts).catch(() => {});
  });
  const providers = new ProvidersService({
    paths,
    secrets: chatOpts.secrets ?? new KeyringSecretStore(),
    baseUrls: chatOpts.providerBaseUrls,
    links: {
      linked: () => passwordBook.providerLinks(),
      resolve: (id, signal) => passwordBook.resolveKey(id, signal),
    },
  });
  const gmailOpts = chatOpts.gmail ?? {};
  const gmailControl = opts.gmailControl;
  const gmail = new GmailService({
    paths: { settings: paths.gmail, brokerDir: paths.gmailBroker, drafts: paths.gmailDrafts },
    client: gmailOpts.client === undefined ? readGoogleClient(process.env) : gmailOpts.client,
    secrets: gmailOpts.secrets ?? new KeyringGmailSecretStore(),
    oauthBase: gmailOpts.oauthBase,
    gmailBase: gmailOpts.gmailBase,
    fetch: gmailOpts.fetch,
    ...(gmailControl === undefined
      ? {}
      : {
          openBrowser: (url: string) => gmailControl({ action: 'open', url }),
          focusApp: () => gmailControl({ action: 'focus' }),
        }),
  });
  void gmail.start().catch(() => {});
  const imessageOpts = chatOpts.imessage ?? {};
  const imessageControl = opts.imessageControl;
  const imessage = new IMessageService({
    paths: {
      settings: paths.imessage,
      mirrorDb: paths.imessageMirror,
      outboxManifest: paths.imessageOutboxManifest,
      brokerDir: paths.imessageBroker,
      drafts: paths.imessageDrafts,
      chatDb: imessageOpts.chatDb ?? defaultChatDbPath(workHome),
      homeDir: workHome,
    },
    platform: imessageOpts.platform,
    execFile: imessageOpts.execFile,
    now: imessageOpts.now,
    syncDebounceMs: imessageOpts.syncDebounceMs,
    fallbackSweepMs: imessageOpts.fallbackSweepMs,
    rateLimitPerMinute: imessageOpts.rateLimitPerMinute,
    rateLimitPerHour: imessageOpts.rateLimitPerHour,
    ...(imessageControl === undefined
      ? {}
      : {
          openSystemSettings: (url: string) => imessageControl({ action: 'open', url }),
          focusApp: () => imessageControl({ action: 'focus' }),
        }),
  });
  void imessage.start().catch(() => {});
  const browser =
    opts.browserControl === undefined
      ? undefined
      : new BrowserService({ dir: paths.browserBroker, control: opts.browserControl });
  const github = new GithubService({ base: workBase, home: workHome, loginPath: workLoginPath, ...opts.github });
  const githubAccount = new GithubAccountService({
    github,
    paths: { settings: paths.github, brokerDir: paths.githubBroker },
    now: opts.github?.now,
  });
  void githubAccount.start().catch(() => {});
  // Capture in MAIN follows the saved accounts: each Connect save and Remove tells the book.
  const watchedAccounts: AccountList = {
    list: () => onePasswordAccounts.list(),
    put: async (account) => {
      try {
        return await onePasswordAccounts.put(account);
      } finally {
        passwordBook.accountsChanged();
      }
    },
    remove: async (id) => {
      try {
        return await onePasswordAccounts.remove(id);
      } finally {
        passwordBook.accountsChanged();
      }
    },
  };
  const onePassword = new OnePasswordService({
    base: workBase,
    home: workHome,
    loginPath: workLoginPath,
    ...opts.onePassword,
    storePath: paths.onePassword,
    accounts: watchedAccounts,
    control: opts.onePasswordControl,
    onRemove: (id) => passwordBook.forgetAccount(id),
  });
  const peek = new PeekService({ book: passwordBook, control: opts.peekControl, kept: opts.peekKept });
  peek.start();
  const agentLogins = new AgentLogins({
    book: passwordBook,
    brokerDir: paths.loginsBroker,
    peek,
    // `chat` is made below; a call reaches this only once a session holds a key, after it exists.
    ask: (session, ask, signal) => chat.askLogin(session.mode, session.key, ask, signal),
    peerLed: (session) => chat.loginsPeerLed(session.mode, session.key),
    stops: (session) => chat.loginStop(session.mode, session.key),
    ended: (sessionId, end) => chat.loginEnded(sessionId, end),
    ...(browser === undefined ? {} : { agentTabOrigin: (sessionId) => browser.pageOrigin(sessionId) }),
  });
  const readEndpoint = chatOpts.readEndpoint ?? (() => readDesktopEndpoint());
  const readSession = async (path: string): Promise<SessionDetailResponse | null> => {
    const response = await worker.call({ method: 'GET', path });
    if (response.ok) return response.body as SessionDetailResponse;
    if (response.code === 'E_NOT_FOUND' || response.code === 'E_BAD_REQUEST') return null;
    throw new Error('session read failed');
  };
  const chat = new ChatService({
    paths,
    readEndpoint,
    modelSize: chatOpts.modelSize,
    resolveAgent: () => resolveAgent(chatOpts.agentCommand),
    readSession: (id) => readSession(`/api/sessions/${encodeURIComponent(id)}`),
    readPersonalSession: (id) => readSession(`/api/sessions/${encodeURIComponent(id)}/personal`),
    readTraceCalls: async (query) => {
      const search = new URLSearchParams({ model: query.model, from: String(query.from), to: String(query.to) });
      const response = await worker.call({ method: 'GET', path: `/api/metrics/context-calls?${search.toString()}` });
      return response.ok ? (response.body as ContextCallsResponse).calls : null;
    },
    contextSizes: chatOpts.contextSizes ?? metricsContextDir(),
    providers,
    gmail,
    imessage,
    github: githubAccount,
    browser,
    logins: agentLogins,
    live: localReadLive,
    readLocalLive: () => localReadLive.readNow(),
    clientVersion: dashboardVersion(),
    webServer: { command: chatOpts.node?.command ?? webServerCommand(), script: webServerScript() },
    installAgent: chatOpts.installAgent,
    extraCaCerts: process.env.NODE_EXTRA_CA_CERTS,
    workAgentHome: agentHome,
    baseEnv: chatOpts.baseEnv,
    workLoginPath,
    tempRoots: chatOpts.tempRoots,
    engineHost: () => engineHost(),
    pageGoneMs: chatOpts.pageGoneMs,
    homeDir: chatOpts.homeDir,
    timings: chatOpts.timings,
    createBudgetMs: chatOpts.createBudgetMs,
    flushMs: chatOpts.flushMs,
    stateCoalesceMs: chatOpts.stateCoalesceMs,
    appEnds: chatOpts.appEnds,
    onBusyChange: () => {
      chatOpts.onBusyChange?.();
      personal?.busyChanged(chat.workingModels());
    },
    notices,
    canReachPerson: () => {
      const host = remoteFeed.current()?.host;
      return host !== undefined && host.mode !== 'off' && host.devices.some((device) => device.push === true);
    },
    gitDeps: chatOpts.gitDeps,
    ...(chatOpts.personal?.now === undefined ? {} : { now: chatOpts.personal.now }),
    genui: opts.genui,
  });
  const stopReachWatch = remoteFeed.subscribe(() => chat.reachChanged());
  const userSkills = new UserSkillsService({
    paths,
    agentHome,
    homeDir: workHome,
    baseEnv: workBase,
    loginPath: workLoginPath,
    resolveAgent: () => resolveAgent(chatOpts.agentCommand),
    workFolderRules: chat.folderRules,
    workSettings: () => chat.getWorkSettings(),
    gitDeps: chatOpts.gitDeps,
    ...opts.userSkills,
  });
  const engineRefresh = new EngineRefresh({
    readEndpoint,
    remoteEngine: isRemoteEngineActive,
    refreshed: () => {
      chat.modelsChanged();
      personal?.engineChanged();
    },
  });
  const systemone = new SystemOneService({
    modelsDir,
    readEndpoint,
    live: localReadLive,
    historyPath: opts.systemOneHistoryPath ?? systemOneHistoryPath(),
  });
  const hostGpuAbort = new AbortController();
  const hostGpu = createHostGpuCache(opts.probeHostGpu ?? (() => probeHostGpu({ signal: hostGpuAbort.signal })), {
    signal: hostGpuAbort.signal,
  });
  const images = new ImagesService({
    modelsDir,
    readEndpoint,
    remoteEngine: isRemoteEngineActive,
    hostGpu,
    onBegan: () => {
      notices.picturesBegan();
      personal?.engineWanted();
    },
    onEnded: (line) => {
      notices.picturesEnded(line);
      personal?.busyChanged();
    },
    ...(opts.imagesDir === undefined ? {} : { dir: opts.imagesDir }),
    ...(opts.moveToTrash === undefined ? {} : { moveToTrash: opts.moveToTrash }),
  });
  personal = createPersonal({
    chat,
    providers,
    images,
    notices: notices.personal,
    main: opts.personal ?? null,
    dir: paths.personal,
    homeDir: workHome,
    readEndpoint,
    live: localReadLive,
    isEngineElsewhere: isRemoteEngineActive,
    tests: chatOpts.personal,
  });
  if (personal !== null) openPersonal(personal);
  let engineGpu: CatalogGpuInfo | undefined;
  let engineGpuInFlight = false;
  /** The facts of the computer whose engine this app uses, asked once for each connection, again after a failure. */
  let remoteHost: { source: string; host?: EngineHost; askAgainAt?: number } | null = null;
  const remoteEngineHost = (active: RemoteState['active']): EngineHost | undefined => {
    const source = engineSourceKey(active);
    if (remoteHost?.source === source && performance.now() < (remoteHost.askAgainAt ?? Infinity))
      return remoteHost.host;
    const asked: NonNullable<typeof remoteHost> = { source };
    remoteHost = asked;
    if (active.hostId !== null && opts.remoteControl !== undefined) {
      const failed = (): void => {
        asked.askAgainAt = performance.now() + REMOTE_HOST_RETRY_MS;
      };
      opts.remoteControl({ action: 'host-api', hostId: active.hostId, method: 'GET', path: 'host' }).then((res) => {
        const info = res.ok ? (res.body as ManagedHostInfo | null) : null;
        if (info === null) return failed();
        if (remoteHost !== asked) return;
        asked.host = { totalMemBytes: info.totalMemBytes, platform: info.platform, gpu: info.gpu };
        chat.modelsChanged();
      }, failed);
    }
    return undefined;
  };
  const engineHost = (): EngineHost | undefined => {
    const active = remoteFeed.current()?.active;
    if (active?.mode === 'remote-engine') return remoteEngineHost(active);
    if (engineGpu === undefined && !engineGpuInFlight && process.platform !== 'darwin') {
      engineGpuInFlight = true;
      void hostGpu().then((gpu) => {
        engineGpuInFlight = false;
        if (gpu === undefined) return;
        engineGpu = gpu;
        chat.modelsChanged();
      });
    }
    return {
      totalMemBytes: totalmem(),
      platform: process.platform,
      ...(engineGpu === undefined ? {} : { gpu: engineGpu }),
    };
  };
  const appUpdate = new AppUpdateFeed();
  const context: MainApiContext = {
    modelsDir,
    tracesDir,
    runtimeDir,
    cacheRoot,
    prefixCacheRoot,
    inferenceSettingsPath,
    downloads,
    codingAgents,
    live,
    chat,
    dictationEndpoint: readEndpoint,
    userSkills,
    providers,
    gmail,
    imessage,
    personal: personal ?? undefined,
    systemone,
    images,
    github,
    githubAccount,
    onePassword,
    passwordBook,
    peek,
    hostGpu,
    engineControl: opts.engineControl,
    whatsNew,
    appUpdate,
    appUpdateControl: opts.appUpdateControl,
    revealControl: opts.revealControl,
    remoteFeed,
    remoteControl: opts.remoteControl,
  };
  const keySources = {
    needles: () => chat.exportNeedles(),
    githubToken: () => github.heldToken(),
    env: workBase,
    home: workHome,
  };
  const exportNames = { ...hostNames(workHome), ...opts.exportNames };
  const checkEngine = () => chat.checkEngine().catch(() => null);
  const exportChecks = new ModelChecks({
    engine: checkEngine,
    text: async (id, snapshot) => {
      const response = await worker.call({
        method: 'POST',
        path: `/api/sessions/${encodeURIComponent(id)}/export/check-text`,
        body: { snapshot },
        route: EXPORT_CHECK_TEXT_ROUTE,
      });
      if (!response.ok) return 'expired';
      return response.body as { text: string; total: number; model: string | null };
    },
    send: (target, payload, options) => createMessage(target, payload, options),
  });
  context.exportChecks = exportChecks;
  const exportHost = () => {
    const livePromise = live.readLocalNow().catch(() => null);
    return exportHostInput({
      ...keySources,
      live: async () => {
        const current = await livePromise;
        if (current === null) throw new Error('live state unavailable');
        return current;
      },
      names: exportNames,
      version: appVersion,
      browser: () => ({ available: browser !== undefined }),
      diskFreeBytes: async () => {
        try {
          const fs = await statfs(modelsDir);
          return Number(fs.bavail) * Number(fs.bsize);
        } catch {
          return null;
        }
      },
      gpu: async () => (await hostGpu()) ?? null,
      nativeErrorFile: async () => {
        if (opts.nativeErrorFile !== undefined) return opts.nativeErrorFile();
        const envFile = workBase.MLX_NATIVE_ERROR_FILE?.trim();
        if (envFile !== undefined && envFile.length > 0) return envFile;
        const dir = opts.traceDir?.trim() || workBase.MLX_DESKTOP_TRACE_DIR?.trim();
        if (dir === undefined || dir.length === 0) return null;
        const current = await livePromise;
        const gen = current?.supervisor?.generation;
        if (typeof gen !== 'number' || !Number.isSafeInteger(gen) || gen <= 0) return null;
        return join(dir, `inference-${gen}.native-errors.log`);
      },
      chatState: async () => {
        const state = await chat.state();
        return { agent: { tag: state.agent.tag }, models: state.models };
      },
    });
  };

  // The boot ingest runs inside the worker; only the periodic rescan is driven
  // from here. It is the backstop of the live watcher's ingest, and reports to it.
  const ingestTimer = setInterval(() => {
    void worker.ingest().then(notifyIngested);
  }, opts.ingestIntervalMs ?? INGEST_INTERVAL_MS);
  ingestTimer.unref();

  let draining: Promise<void> | null = null;

  const drain = (): Promise<void> => {
    draining ??= (async () => {
      clearInterval(ingestTimer);
      // First: the stops below end work that did not end by itself.
      notices.close();
      stopRemoteEngineWatch();
      stopSavedHostsWatch();
      stopReachWatch();
      hostGpuAbort.abort();
      exportChecks.close();
      engineRefresh.close();
      live.close();
      localLive?.close();
      // Abort and drain in-flight downloads BEFORE anything else so a shutdown
      // (SIGINT/SIGTERM → `process.exit`) can't kill the process mid-write and
      // orphan a partial, potentially multi-GB `.staging` tree, nor let a
      // background job publish a model after the runtime is considered closed.
      await Promise.all([
        downloads.shutdown(),
        codingAgents.close(),
        chat.close(closePersonal(personal)),
        systemone.close(),
        images.close(),
        userSkills.dispose(),
      ]);
      // After the agents: the token file, the browser socket and the sign-in socket go with the app, and no provider step
      // (the skill sync) is left writing.
      await Promise.all([
        gmail.close(),
        imessage.close(),
        githubAccount.close(),
        providers.close(),
        browser?.close(),
        agentLogins.close(),
      ]);
      // `clearInterval` only stops FUTURE ticks: a rescan already in flight kept
      // running while the database closed underneath it, which only ever looked
      // harmless because the ingest catch swallowed the resulting "database is
      // not open". The worker awaits its chain to a fixpoint for us.
      await worker.drain();
    })();
    return draining;
  };

  async function executeCall(c: ApiCall, signal: AbortSignal | undefined, peer: boolean): Promise<ApiResponse> {
    if (signal?.aborted) {
      return failure('E_UNAVAILABLE', 'Dashboard request was cancelled before it started');
    }
    let url: URL;
    try {
      // A constant, trusted base: only the path + query of `c.path` are used.
      url = new URL(c.path, 'http://localhost');
    } catch {
      return failure('E_BAD_REQUEST', `Malformed request path ${c.path}`);
    }
    if (!isApiPath(url.pathname)) {
      return failure('E_NOT_FOUND', `No route matches ${c.method} ${url.pathname}`);
    }
    try {
      // Ownership is data on the route, never a path list here. An unmatched
      // request has no owner and is answered locally — its 405/404 needs no
      // context, and a garbage path never costs a round trip.
      //
      // INSIDE the try: deciding the owner runs the same route matcher, which
      // decodes each `:param`. A malformed escape threw from here, above the
      // catch, so `call` rejected instead of answering — breaking the contract
      // the catch below exists to keep. `worker.call` returns envelopes rather
      // than throwing, so nesting it changes nothing else.
      const route = routePatternFor(c.method, url.pathname);
      if (route?.pattern === PROMPT_PICTURES_ROUTE) {
        // Only this thread holds the pictures of messages sent in this app run; the worker reads the disk ones.
        const id = decodeURIComponent(splitSegments(url.pathname)[2]!);
        return await answerPromptPictures(
          url.searchParams,
          (ref, block) => chat.livePicture(id, ref, block),
          (keys) =>
            worker.call(
              {
                method: 'GET',
                path: `/api/sessions/${encodeURIComponent(id)}/prompt-pictures?${new URLSearchParams({ keys }).toString()}`,
                route: PROMPT_PICTURES_ROUTE,
              },
              signal,
            ),
        );
      }
      if (route?.pattern === EXPORT_SCAN_ROUTE) {
        // The worker holds no secret: the app's keys and tokens go with the call, and the page's body never does.
        if (c.bodyError !== undefined) return failure('E_BAD_REQUEST', c.bodyError);
        try {
          noBody(c.body);
        } catch {
          return failure('E_BAD_REQUEST', 'This request takes no body.');
        }
        const host = await exportHost();
        const response = await worker.call(
          { method: c.method, path: c.path, body: { host }, route: route.pattern },
          signal,
        );
        if (!response.ok) return response;
        const model = (response.body as { model: string | null }).model;
        const check = { model: checkModel(await checkEngine(), model) };
        return { ...response, body: { ...(response.body as object), check } };
      }
      // Only the model check reads a scan's text, and only the Chat service a session of Personal; a page never does.
      if (route?.pattern === EXPORT_CHECK_TEXT_ROUTE || route?.pattern === PERSONAL_SESSION_ROUTE) {
        return failure('E_NOT_FOUND', 'No such route.');
      }
      if (route?.pattern === EXPORT_SAVE_ROUTE) {
        if (c.bodyError !== undefined) return failure('E_BAD_REQUEST', c.bodyError);
        const body = readExportSaveBody(c.body);
        if (typeof body === 'string') return failure('E_BAD_REQUEST', body);
        // Read again: a key the scan could not read is taken out of the zip too.
        const keys = await exportKeys(keySources);
        const response = await worker.call(
          { method: c.method, path: c.path, body: { choice: body, keys }, route: route.pattern },
          signal,
        );
        if (!response.ok) return response;
        return { ...response, body: { ...(response.body as object), canReveal: opts.revealControl !== undefined } };
      }
      if (peer && route?.pattern === RUNTIME_LIVE_ROUTE) {
        if (signal?.aborted) {
          return failure('E_UNAVAILABLE', 'Dashboard request was cancelled before it started');
        }
        return { ok: true, status: 200, body: await live.readLocalNow() };
      }
      if (route?.pattern === RUNTIME_SERIES_ROUTE && c.method === 'GET') {
        if (peer) {
          const parsed = validateRuntimeSeriesQuery(url.searchParams);
          if (!parsed.ok) return parsed.response;
          // Commit freshly-written local JSONL samples before reading SQLite so headless hosts return up-to-date series.
          await refreshLocalSeriesIngest();
          if (signal?.aborted) {
            return failure('E_UNAVAILABLE', 'Dashboard request was cancelled before it started');
          }
        } else if (isRemoteEngineActive() && opts.remoteControl !== undefined) {
          const parsed = validateRuntimeSeriesQuery(url.searchParams);
          if (!parsed.ok) return parsed.response;
          if (signal?.aborted) {
            return failure('E_UNAVAILABLE', 'Dashboard request was cancelled before it started');
          }
          const hostId = remoteFeed.current()?.active.hostId ?? undefined;
          return await opts.remoteControl({
            action: 'remote-engine-series',
            from: parsed.from,
            to: parsed.to,
            bucketMs: parsed.bucketMs,
            ...(hostId ? { hostId } : {}),
          });
        }
      }
      if (route?.thread === 'worker') {
        const text = c.method === 'GET' ? sessionTextRoute(url.pathname) : null;
        const needles = text === null ? null : chat.redactionNeedles();
        const response = await worker.call(
          {
            method: c.method,
            path: c.path,
            body: c.body,
            ...(c.bodyError !== undefined ? { bodyError: c.bodyError } : {}),
            route: route.pattern,
          },
          signal,
        );
        if (response.ok && route.pattern === DELETE_MODEL_ROUTE) engineRefresh.changed();
        if (needles === null || !response.ok) return response;
        return { ...response, body: redactSessionText(response.body, text === 'detail', await needles) };
      }
      if (signal?.aborted) {
        return failure('E_UNAVAILABLE', 'Dashboard request was cancelled before it started');
      }
      return await dispatchMain(context, {
        method: c.method,
        pathname: url.pathname,
        query: url.searchParams,
        body: c.body,
        ...(c.bodyError !== undefined ? { bodyError: c.bodyError } : {}),
        ...(signal !== undefined ? { signal } : {}),
        ...(peer ? { peer: true as const } : {}),
      });
    } catch (err) {
      // `dispatchMain` converts handler throws itself; this catches a fault in
      // matching (e.g. `decodeURIComponent` on a malformed `%` escape) so the
      // documented "never rejects" contract holds for every caller.
      return toFailure(err);
    }
  }

  return {
    modelsDir,
    tracesDir,
    runtimeDir,
    cacheRoot,
    prefixCacheRoot,
    agentHome,
    context,
    call(c: ApiCall, signal?: AbortSignal): Promise<ApiResponse> {
      return executeCall(c, signal, false);
    },
    callPeer(c: ApiCall, signal?: AbortSignal): Promise<ApiResponse> {
      return executeCall(c, signal, true);
    },
    subscribe(jobId: string, listener: (event: DownloadEvent) => void): () => void {
      return downloads.subscribe(jobId, listener);
    },
    watchLive(listener: (event: LiveEvent) => void): () => void {
      const stopLive = live.subscribe(listener);
      const current = appUpdate.get();
      if (current !== null) listener({ type: 'app-update', state: current });
      const stopUpdate = appUpdate.subscribe((state) => listener({ type: 'app-update', state }));
      const stopRemote = remoteFeed.subscribe((state) => listener({ type: 'remote', state }));
      return () => {
        stopLive();
        stopUpdate();
        stopRemote();
      };
    },
    watchLocalLive(listener: (event: LiveEvent) => void): () => void {
      if (draining !== null) return () => {};
      const stopLive = ensureLocalLive().subscribe(listener);
      const current = appUpdate.get();
      if (current !== null) listener({ type: 'app-update', state: current });
      const stopUpdate = appUpdate.subscribe((state) => listener({ type: 'app-update', state }));
      return () => {
        stopLive();
        stopUpdate();
      };
    },
    setAppUpdate(value: unknown): boolean {
      const state = readAppUpdateState(value);
      if (state === null) return false;
      appUpdate.set(state);
      return true;
    },
    setRemoteState(value: unknown): boolean {
      return remoteFeed.update(value);
    },
    addPeekSaves(saves: readonly unknown[]): Promise<void> {
      return peek.addLateSaves(saves);
    },
    watchChat(
      scope: ChatScope,
      send: (event: ChatHostEvent | ConversationEvent) => void,
      origin?: WatchOrigin,
    ): () => void {
      return chat.watch(scope, send, origin);
    },
    watchSystemOne(jobId: string, listener: (event: SystemOneJobSnapshot) => void): () => void {
      return systemone.watch(jobId, listener);
    },
    watchImages(listener: (event: ImagesEvent) => void): () => void {
      return images.watch(listener);
    },
    busyConversations(): string[] {
      return chat.busyConversations();
    },
    closingConversations(): string[] {
      return chat.closingConversations();
    },
    workerQueue(): WorkerQueue | null {
      return worker.queue();
    },
    ingestNow(): Promise<IngestSummary> {
      return worker.ingest();
    },
    drain,
    async close(): Promise<void> {
      // Even a failed drain must not leave the database worker alive. The drain
      // rejection remains the caller-visible proof that shutdown was not clean,
      // while close keeps its separate bounded teardown guarantee. Preserve both
      // errors if teardown itself also fails; otherwise a terminate failure would
      // hide the earlier unconfirmed ingest barrier.
      let drainFailed = false;
      let drainError: unknown;
      try {
        await drain();
      } catch (error) {
        drainFailed = true;
        drainError = error;
      }
      try {
        await worker.close();
      } catch (closeError) {
        if (drainFailed) {
          throw new AggregateError([drainError, closeError], 'Dashboard runtime failed to drain and close cleanly');
        }
        throw closeError;
      }
      if (drainFailed) throw drainError;
    },
  };
}
