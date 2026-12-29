/**
 * The transport-independent handler contract.
 *
 * A handler receives the context of the thread that owns its route plus an
 * {@link ApiRequest} (one already-parsed call) and returns its response body, or
 * throws an `ApiError`. Nothing here knows about `node:http`: the same handlers
 * serve the HTTP adapter in `server.ts` and the Electron MessagePort bridge.
 *
 * The resources are split by THREAD, because they live on different ones. The
 * SQLite handle (`node:sqlite` + drizzle are synchronous) and every synchronous
 * filesystem walk run on the database worker; the download manager stays on the
 * thread that owns the transport so progress events and a cancel click are never
 * queued behind a multi-second query. Which context a handler declares is what
 * pins it to a thread — `routes.ts` cannot put it on the other one.
 */

import type { CatalogGpuInfo } from '@mlx-node/agent/catalog';

import type { AgentSessionsReader } from '../agent-sessions/reader.js';
import type { AppUpdateAction, AppUpdateFeed } from '../app-update.js';
import type { EndpointReader } from '../chat/agent/endpoint.js';
import type { GithubAccountService } from '../chat/github-account/service.js';
import type { GmailService } from '../chat/gmail-account/service.js';
import type { IMessageService } from '../chat/imessage-account/service.js';
import type { WorkIndex } from '../chat/index-file.js';
import type { ProvidersService } from '../chat/providers/service.js';
import type { ChatService } from '../chat/service.js';
import type { UserSkillsService } from '../chat/user-skills/service.js';
import type { CodingAgentsService } from '../coding-agents.js';
import type { DashboardDb } from '../db/open.js';
import type { DownloadManager } from '../download.js';
import type { SnapshotStore } from '../export/export.js';
import type { ModelChecks } from '../export/model-check.js';
import type { GithubService } from '../github/service.js';
import type { ImagesService } from '../images/service.js';
import type { LiveWatcher } from '../live.js';
import type { PasswordBookService } from '../onepassword/book-service.js';
import type { PeekService } from '../onepassword/peek-service.js';
import type { OnePasswordService } from '../onepassword/service.js';
import type { PersonalApi } from '../personal/ports.js';
import type { RemoteFeed } from '../remote/feed.js';
import type { SystemOneService } from '../systemone.js';
import type { WhatsNewStore } from '../whats-new.js';
import { ApiError } from './errors.js';
import type { RemoteControlHandler } from './handlers/remote.js';

export interface IngestPassResult {
  files: number;
  records: number;
  pruned: number;
  warnings: string[];
}

export interface IngestSummary {
  traces: IngestPassResult;
  runtime: IngestPassResult;
}

/** The summary of a pass that could not run. */
export function failedIngestSummary(reason: string): IngestSummary {
  return {
    traces: { files: 0, records: 0, pruned: 0, warnings: [reason] },
    runtime: { files: 0, records: 0, pruned: 0, warnings: [reason] },
  };
}

/** Resolved locations, readable from either thread (both are handed the same values). */
export interface ApiPaths {
  modelsDir: string;
  tracesDir: string;
  /** Inference runtime series and live heartbeats. */
  runtimeDir: string;
  /** Cold-tier root; `undefined` lets `cache.ts` resolve the running-tier default. */
  cacheRoot: string | undefined;
  /** Model caches root; `undefined` = `~/.cache/mlx-node/prefix-cache`. */
  prefixCacheRoot: string | undefined;
}

/** The database worker's context: it alone holds the SQLite handle and the ingest chain. */
export interface WorkerApiContext extends ApiPaths {
  dash: DashboardDb;
  /** Serialized incremental rescan (traces and runtime series). */
  runIngest: () => Promise<IngestSummary>;
  /** grok-build (`mlx agent`) config home; sessions live under `<agentHome>/sessions`. */
  agentHome: string;
  /** Long-lived so its parse caches survive between calls. */
  agentSessions: AgentSessionsReader;
  /** The Chat agent home's sessions (`~/.mlx-node/chat/chat-agent`); every row is a Chat conversation. */
  chatSessions: AgentSessionsReader;
  /** The sessions of Personal, its background runs too: in no list, and nothing of them is changed or exported here. */
  personalSessions: AgentSessionsReader;
  /** A read-only view of `conversations.json`: the Work sessions the app created. The main thread writes it. */
  chatIndex: () => WorkIndex;
  /** `scratch-folders.json`: the folders Work without a folder made. Only their rows are marked. Read only here. */
  scratchFolders: string;
  /** Per-session prompt size files (`~/.mlx-node/metrics/context`). */
  contextSizesDir?: string;
  /** Per-session composer records (`~/.mlx-node/chat/composer`), used to read session-level flags like `perfMetrics`. */
  composerDir?: string;
  /** Where Export for debug saves its zip (`~/Downloads`). */
  exportDir?: string;
  /** Export for debug's snapshots, between the scan and the save. */
  exportSnapshots?: SnapshotStore;
  /** Resolves when the trace totals hold all but a few rows. Absent where nothing fills them in the background. */
  traceTotalsSettled?: () => Promise<void>;
}

/** What the Engine page asks of the app's inference engine. */
export type EngineAction = 'start' | 'stop';

/** The transport thread's context: it alone holds the download manager and the live watcher. */
export interface MainApiContext extends ApiPaths {
  downloads: DownloadManager;
  live: LiveWatcher;
  /**
   * The shared desktop inference settings file (`~/.mlx-node/desktop/inference-settings.json`).
   * Tests and the dev harness point it at a throwaway file; the sidecar reads the same default.
   */
  inferenceSettingsPath?: string;
  codingAgents?: CodingAgentsService;
  /** Chat and Work conversations and their agent processes. */
  chat?: ChatService;
  /** Local desktop engine. Its token stays on the transport thread. */
  dictationEndpoint?: EndpointReader;
  /** User and project skills installer, updater, and marketplace manager. */
  userSkills?: UserSkillsService;
  /** Web search providers: selection, keys, skill folders. */
  providers?: ProvidersService;
  /** Gmail: the sign-in, the switches, Send. */
  gmail?: GmailService;
  /** iMessage: TCC permissions, read-only mirror sync, switches, remote control, confirmation-gated Send. */
  imessage?: IMessageService;
  /** Personal: the thread, its messages, jobs and notes. Absent: its routes answer 404. */
  personal?: PersonalApi;
  /** System One (Clairic + CLEF) async job runner and history. */
  systemone?: SystemOneService;
  /** The Images page: the saved pictures and the line of runs. */
  images?: ImagesService;
  /** The GitHub CLI: sign-in state and link lookups, in memory only. */
  github?: GithubService;
  /** GitHub for the agents: the sign-in state with the switch for Personal, and the reads of `mlx_github`. */
  githubAccount?: GithubAccountService;
  /** 1Password: where the app is, the saved accounts, and Connect through the helper. */
  onePassword?: OnePasswordService;
  /** The Password book: the 1Password logins Portato may ask for, by reference, and its two switches. */
  passwordBook?: PasswordBookService;
  /** Peek sign-in: the book's logins for a page, and the fill through MAIN. */
  peek?: PeekService;
  /** Host GPU capability probe (cached per runtime; absent in bare unit-test stubs). */
  hostGpu?: () => Promise<CatalogGpuInfo | undefined>;
  /** Starts or stops the desktop app's engine. Absent outside the desktop app: the engine routes then answer 503. */
  engineControl?: (action: EngineAction) => void;
  /** What's new after an update: the last app version whose notes the user saw. */
  whatsNew?: WhatsNewStore;
  /** The desktop app's update state, as MAIN last posted it. */
  appUpdate?: AppUpdateFeed;
  /** Hands the window's update action to MAIN. Absent outside the desktop app: `POST /api/app/update` then answers 503. */
  appUpdateControl?: (action: AppUpdateAction) => void;
  /**
   * Shows a saved debug export or picture, or the pictures folder, in Finder, through MAIN. Absent outside the desktop
   * app: the reveal routes then answer 503.
   */
  revealControl?: (path: string) => void;
  /** Export for debug's model checks. */
  exportChecks?: ModelChecks;
  /** Remote access state, as MAIN last posted it. */
  remoteFeed?: RemoteFeed;
  /** Hands remote access actions to MAIN. Absent outside the desktop app: mutating `/api/remote/*` routes answer 503. */
  remoteControl?: RemoteControlHandler;
}

/**
 * Both halves at once. No thread owns this — it is the input to the omniscient
 * {@link dispatch}, used by callers that genuinely hold everything (a test
 * driving the route table against stubs).
 */
export interface ApiContext extends WorkerApiContext, MainApiContext {}

/** One already-parsed API call. */
export interface ApiRequest {
  method: string;
  /** Path only, no query string. */
  path: string;
  query: URLSearchParams;
  /** `:param` values captured from the matched route. */
  params: Record<string, string>;
  /** Parsed request payload (`null` when the caller sent none). */
  body: unknown;
  /**
   * Set instead of {@link body} when the transport could not parse the payload
   * (malformed JSON, over the size cap). Kept as data rather than raised at
   * parse time so each handler surfaces it exactly where it used to `await` the
   * body — preserving handlers whose identity/ownership checks run first.
   */
  bodyError?: string;
  /**
   * Aborts once the caller withdrew the call: its deadline passed, or its connection was retired or closed. A handler
   * whose work goes on outside this process (a Peek fill in MAIN) stops it here; the rest ignore it.
   */
  signal?: AbortSignal;
  /**
   * A paired Remote Control peer sent the call. Set only by the runtime's peer entry (`DashboardRuntime.callPeer`, which
   * `remote/scope.ts` uses for every peer call), never from anything the call carries; main-thread routes only.
   */
  peer?: true;
}

/**
 * A route handler: return the response body, or throw an `ApiError`. The return
 * type covers a promise too (`unknown` subsumes it) — `dispatch` awaits whatever
 * comes back, so a handler may be sync or async.
 *
 * `C` is the context the handler needs, and therefore the thread it can run on:
 * a handler declaring {@link ApiPaths} fits either side, one declaring
 * {@link WorkerApiContext} only fits a worker route.
 */
export type Handler<C = ApiContext> = (ctx: C, req: ApiRequest) => unknown;

/**
 * The request payload, or a 400 when the transport failed to parse it. Call this
 * at the point the old handler `await`ed `readJsonBody`, so earlier checks
 * (404 on an unknown id, …) keep winning over a body-parse failure.
 */
export function requireBody(req: ApiRequest): unknown {
  if (req.bodyError !== undefined) throw ApiError.badRequest(req.bodyError);
  return req.body;
}

export function toNum(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'bigint') return Number(value);
  return null;
}

export function toInt(value: unknown): number {
  const n = toNum(value);
  return n === null ? 0 : Math.trunc(n);
}

/** Positive-integer query param, or `null`. */
export function queryInt(query: URLSearchParams, name: string): number | null {
  const raw = query.get(name);
  if (raw === null || raw === '') return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}
