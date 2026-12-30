/**
 * `@mlx-node/server/host` — the reusable inference-host bootstrap.
 *
 * Everything a process needs to go from "a directory of downloaded models" to
 * "a listening Anthropic/OpenAI-compatible endpoint with typed resident models
 * and a working `/model` swap", with none of the opinions about WHO supervises
 * the process.
 *
 * That last part is why this is a module rather than a CLI flag. The two known
 * front-ends invert the supervision relationship:
 *
 *   - `mlx launch claude` starts the host, then spawns and supervises a child
 *     (`claude`), and exits when the child does.
 *   - The desktop app's Electron `utilityProcess` IS the child; the host is
 *     supervised, gets told when to shut down, and may be SIGKILLed.
 *
 * `mlx serve` is the third, degenerate case — nothing above, nothing below —
 * and doubles as the terminal-visible reproduction of the sidecar when the
 * utilityProcess wedges.
 *
 * A subpath export rather than part of `@mlx-node/server`'s main entry, so
 * importing the plain HTTP handler does not drag in `@mlx-node/lm` and model
 * loading.
 *
 * ## Ownership
 *
 * The returned host owns, and disposes on {@link InferenceHost.close}:
 *   1. the HTTP server,
 *   2. the SSD caches of the loaded models (their `closeCache`, then the
 *      process tier's drain),
 *   3. the verbose request logger (when `logDir` is set),
 *   4. the `PagedConfigOverrideManager`'s temp root,
 *   5. the runtime sampler (series + `live-<pid>.json` heartbeat).
 *
 * The server goes first because the logger records a request from that
 * request's own `finish`/`close` handler. Ending the log streams while a
 * request is still draining loses exactly the completion lines a verbose
 * shutdown exists to capture. The temp root goes last because a
 * still-draining request may still be reading a cloned config. Each step is
 * independently guarded — one failing disposer must not strand the ones
 * after it.
 */

import { stat } from 'node:fs/promises';
import type { Server } from 'node:http';

import * as core from '@mlx-node/core';
import {
  coldCacheDrain as coldCacheDrainNative,
  estimateQwen35ContextWindow,
  estimateQwen4ExpContextWindow,
  releaseNativeGgufLease,
  setResidencyKeepAlive as setResidencyKeepAliveNative,
  sweepCacheLeftovers as sweepCacheLeftoversNative,
  type Qwen35ContextEstimate,
  type Qwen35LoadOptions,
  type Qwen4ExpLoadOptions,
  type RuntimeCapabilities,
} from '@mlx-node/core';
import {
  discoverImageModels,
  type DiscoveredImageModel,
  type ImageModelName,
  type ImageSpeed,
  type ImageTask,
} from '@mlx-node/image/catalog';
import {
  loadModel as loadModelNative,
  PagedConfigOverrideManager,
  supportsAutomaticDFlash2,
  type LoadableModel,
  type LoadModelOptions,
} from '@mlx-node/lm';
import {
  findDFlash2Draft,
  findExternalHy4Dfly2Draft,
  findExternalInkling2DFlash2Draft,
  findExternalQwen4DFlash2Draft,
  findHy4Dfly2Draft,
  isDFlash2Companion,
} from '@mlx-node/lm/draft-companion';
import { familyDataFor, filterFamilyLoadOptions } from '@mlx-node/lm/family-data';
import { discoverRerankers, type DiscoveredReranker } from '@mlx-node/rerank/catalog';
import { validateRerankerFamilies, familyLoadOptions } from '@mlx-node/rerank/protocol';
import type { RerankerFamilyOptions, RerankerModel } from '@mlx-node/rerank/types';

import type { AudioModel } from '../audio-registry.js';
import type { AudioServiceOptions } from '../audio-service.js';
import type { ServerHealth } from '../health.js';
import { resolveClearCache } from '../idle-sweeper.js';
import { readResidency, readWarmupReport } from '../native-progress.js';
import { resolveRerankLimits, type RerankServiceOptions } from '../rerank-service.js';
import type { HostKind } from '../runtime-trace.js';
import { createServer, resolveAuthToken, type CloseOptions, type ServerInstance } from '../server.js';
import { FLUSH_MS } from '../supervision.js';
import type { TurnJournalOptions } from '../turn-journal.js';
import { discoverAudioModels, loadAudioModel, audioCapabilities, type DiscoveredAudioModel } from './audio-models.js';
import { resolveCacheDisk } from './cache-disk.js';
import { chatCapability, withCapabilityModels } from './capability-models.js';
import { discoverModels, type DiscoveredModel } from './discover.js';
import { applyEnginePolicy, type EnginePolicy } from './env-policy.js';
import { DEFAULT_IDLE_RELEASE_SECONDS } from './idle-release.js';
import {
  imageCapability,
  loadImagePipeline,
  loadImagePromptRewriter,
  type ImageCapability,
  type ImageCapabilityOptions,
} from './image-models.js';
import { attachLogger as defaultAttachLogger, type Logger } from './logger.js';
import { createModelReleaser, type Collector } from './model-release.js';
import { hostUrl, isLoopbackBindHost, normalizeLoopbackBindHost, pickFreePort } from './net.js';
import { resolveModelsDir } from './paths.js';
import {
  PERSIST_PAGED_CACHE_DEFAULT,
  PERSIST_PAGED_CACHE_ENV,
  resolveColdCapture,
  resolvePersistPagedCache,
  type ColdCaptureBudget,
  type PersistPagedCache,
} from './persist-cache.js';
import { loadRerankModel, rerankCapability } from './rerank-models.js';
import {
  reserveRuntimeStartedAt,
  startRuntimeSampler,
  type RuntimeSampler,
  type TimedLoadInfo,
} from './runtime-sampler.js';
import { createStandby, type Standby } from './standby.js';
import { makeSwapController, type ChatSwapController, type SwapController } from './swap.js';
import { hostTempDirPrefix, sweepOrphanHostTempRoots } from './temp-root.js';

/** Thrown when `modelsDir` holds nothing servable. Carries the dir for the caller's message. */
export class NoModelsDiscoveredError extends Error {
  constructor(readonly modelsDir: string) {
    super(`No models discovered under ${modelsDir}.`);
    this.name = 'NoModelsDiscoveredError';
  }
}

/**
 * Thrown when a bind reachable from the network was asked for with no shared
 * secret to gate it.
 *
 * There is no safe way to serve that: every route but the `/health` liveness
 * carve-out runs inference, so an unauthenticated LAN-reachable bind hands
 * anyone who can route to this machine the GPU, the RAM, and the list of
 * models on disk. Failing at startup is the only outcome the operator can act
 * on — serving-with-a-warning is a warning nobody reads scrolling past a
 * model load.
 */
export class InsecureBindError extends Error {
  constructor(readonly host: string) {
    super(
      `Refusing to bind ${host} without an auth token: every route except /health runs inference. ` +
        `Pass an auth token (mlx serve --auth-token, or MLX_SERVER_AUTH_TOKEN), or bind 127.0.0.1.`,
    );
    this.name = 'InsecureBindError';
  }
}

/** Thrown when a requested model name is not among the discovered ones. */
export class ModelNotFoundError extends Error {
  constructor(
    readonly requested: string,
    readonly modelsDir: string,
    readonly available: string[],
  ) {
    super(`Model "${requested}" not found under ${modelsDir}.`);
    this.name = 'ModelNotFoundError';
  }
}

/** Thrown when a model load is requested after host shutdown reaches its admission boundary. */
export class InferenceHostClosedError extends Error {
  constructor() {
    super('Inference host is closing or closed; model loads are no longer accepted.');
    this.name = 'InferenceHostClosedError';
  }
}

export interface InferenceHostOptions {
  /** Who runs this host; stamped on the runtime series. Default `'embedded'`. */
  hostKind?: HostKind;
  modelResidency?: 'capability' | 'single';
  audio?: AudioServiceOptions;
  rerank?: RerankServiceOptions;
  reranker?: RerankerFamilyOptions;
  loadRerankModel?: (entry: DiscoveredReranker) => Promise<RerankerModel>;
  loadImagePipeline?: ImageCapabilityOptions['load'];
  loadPromptRewriter?: ImageCapabilityOptions['loadPromptRewriter'];
  /** Reads this machine's memory before an image model loads. */
  imageMemory?: ImageCapabilityOptions['memory'];
  loadAudioModel?: (entry: DiscoveredAudioModel) => Promise<AudioModel>;
  /**
   * Port to bind. Omitted ⇒ a free port is picked up-front (so the URL is
   * known before the server starts, which `mlx launch claude` needs in order
   * to bake `ANTHROPIC_BASE_URL` into the child's env). `0` binds an
   * ephemeral port and the real one is read back off the socket.
   */
  port?: number;
  /**
   * Host to bind. Default `127.0.0.1`.
   *
   * A non-loopback value (including the wildcards `0.0.0.0` / `::`) requires
   * an auth token — from {@link InferenceHostOptions.authToken} or
   * `MLX_SERVER_AUTH_TOKEN` — or the call throws {@link InsecureBindError}
   * instead of listening.
   */
  host?: string;
  /** Model discovery root. Default: {@link resolveModelsDir}'s resolution order. */
  modelsDir?: string;
  /**
   * Which discovered model is the bound/default one. Precedence, highest
   * first: this option, `ANTHROPIC_MODEL`, `discovered[0]` (alphabetical).
   * A name that matches nothing discovered throws {@link ModelNotFoundError}
   * rather than silently falling back.
   */
  model?: string;
  /**
   * Start with no model at all instead of throwing {@link NoModelsDiscoveredError}: every model request answers 404
   * until {@link InferenceHost.refreshModels} finds one. A scan that could not read the folder still throws.
   */
  allowEmpty?: boolean;
  /**
   * Called after a refresh changed the list, with {@link InferenceHost.models} as it is now. The refresh ends when it
   * is done; when it fails, the refresh rejects with the new list served, and the next refresh calls it again.
   */
  onModelsChanged?: (models: readonly DiscoveredModel[]) => void | Promise<void>;
  /** Shared secret for every route except `/health`. See `ServerConfig.authToken`. */
  authToken?: string;
  /** When set, every HTTP turn is captured under this directory. */
  logDir?: string;
  /**
   * Engine env policy to apply to `process.env` BEFORE anything can load a
   * model. Omitted ⇒ nothing is written and the engine's own defaults stand.
   * Out-of-process hosts must pass `engineEnvFor(policy)` to `fork({ env })`
   * instead and leave this unset — the vars latch via `OnceLock` on first
   * read, so mutating them in the child is too late.
   */
  enginePolicy?: EnginePolicy;
  /**
   * K/V format of the block-paged pool for qwen3_5 / qwen3_5_moe /
   * qwen4_exp loads and of the flat (DFlash2) cache for qwen3_5 / MoE; other
   * families never see it.
   * Omitted ⇒ the load default.
   */
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  /**
   * Metal memory budget in bytes (`--max-memory`) for the families whose load
   * plans its memory (qwen3_5 / qwen3_5_moe / qwen4_exp / hy_v4_flash); it can only lower the automatic
   * budget. Other families never see it. Omitted ⇒ the automatic budget.
   */
  maxMemoryBytes?: number;
  /**
   * Context token limit (`--max-context`) for qwen3_5 / qwen3_5_moe /
   * qwen4_exp loads: every turn holds at most this many tokens, past the
   * native window with YaRN, and a load whose plan holds fewer fails.
   * hy_v4_flash takes it too, capped at 262,144 with no YaRN. Other
   * families never see it. Omitted ⇒ the window the plan holds.
   */
  maxContextTokens?: number;
  /**
   * SSD cache size (`--max-cache-disk`) for qwen3_5 / qwen3_5_moe / qwen4_exp / hy_v4_flash loads:
   * `'auto'` or a byte count, `'0'` turns the cache off. Their memory plan
   * sets one DFlash2 state's staging aside while the cache is on. Other
   * families never see it. Omitted ⇒ `'auto'`.
   */
  cacheDisk?: string;
  /**
   * The paged KV disk cache switch for every family: the cold tier of
   * `COLD_TIER_RESTORE_FAMILIES`, for qwen3_5 / qwen3_5_moe a persistent
   * SSD state tier (off ⇒ a temporary one that goes at `close()`), likewise
   * for hy_v4_flash, and for qwen4_exp a persistent one (off ⇒ none). Resolved
   * `flag` > `MLX_PERSIST_PAGED_CACHE` > `byDefault` and written to
   * `MLX_PERSIST_PAGED_CACHE` before any load. Omitted ⇒
   * {@link PERSIST_PAGED_CACHE_DEFAULT} (on).
   */
  persistPagedCache?: PersistPagedCache;
  /**
   * The persistent SSD state tier's root (`--cache-dir`) for qwen3_5 /
   * qwen3_5_moe / qwen4_exp / hy_v4_flash loads; needs the switch on. Omitted ⇒
   * `~/.cache/mlx-node/prefix-cache`.
   */
  cacheDir?: string;
  /**
   * Decode time owed per unit of prefill time while other requests generate
   * (`--decode-share`) for qwen3_5 / qwen3_5_moe loads. Other families never
   * see it. Omitted ⇒ 0.5.
   */
  decodeShare?: number;
  /**
   * Int8 activations (`--activations`) for qwen3_5 / qwen3_5_moe loads:
   * `'auto'` lets the paged attention over an int8 pool score int8 queries for
   * rows at position 7,168 or later on M5 and later; `'bf16'` keeps every query
   * bf16. Other families never see it. Omitted ⇒ the load default: `'auto'`
   * for a qwen3_5 load with a DFlash2 draft, `'bf16'` for a qwen3_5 load with
   * none and for qwen3_5_moe.
   */
  activations?: 'auto' | 'bf16';
  /** See `ServerConfig.thinkingTokenBudget`. */
  thinkingTokenBudget?: number;
  /** See `ServerConfig.thinkingCycleGuard`. */
  thinkingCycleGuard?: boolean;
  /** See `ServerConfig.thinkingEndText`. */
  thinkingEndText?: string;
  /** See `ServerConfig.thinkingLevels`. */
  thinkingLevels?: boolean;
  /**
   * Serve every model without its family's output cap (`maxOutputTokens` of the launch preset): a reply is as long as
   * the client's `max_tokens` and the context window allow. For a host whose own client picks the length. Default
   * `false`.
   */
  uncappedOutput?: boolean;
  /** See `ServerConfig.turnJournal`. */
  turnJournal?: TurnJournalOptions;
  /**
   * Write the whole-prompt capture limits (`MLX_COLD_CAPTURE_*`) the env does
   * not set, for the cold tier's per-turn capture walk of the families in
   * `COLD_TIER_RESTORE_FAMILIES`; only when the disk cache is on. Not the
   * qwen3_5 / qwen3_5_moe state tier. Omitted ⇒ the native limits.
   */
  persistWholePrompt?: boolean;
  /**
   * Seconds without a request before the residency is unwired and the chat
   * weights are freed (`--idle-release`); the next request loads them again.
   * Omitted ⇒ {@link DEFAULT_IDLE_RELEASE_SECONDS} (10 minutes); `Infinity`
   * keeps both, though `POST /v1/memory/release` still frees the weights.
   */
  idleReleaseSeconds?: number;
  /**
   * Standby: the chat model stays in memory, and {@link InferenceHost.wake} loads it. `POST /v1/memory/standby` changes
   * it while the host runs. Default `false`.
   */
  standby?: boolean;
  /** The chat model that Standby loads while none was used yet, by name. Omitted or null: the default model. */
  standbyModel?: (models: readonly DiscoveredModel[]) => Promise<string | null>;
  /**
   * Model types whose loads read a config clone with `use_block_paged_cache:
   * true`. Default none: Qwen3.5 dense/MoE ignore the key (on Metal they
   * always serve from the pool).
   */
  pagedModelTypes?: readonly string[];
  /** Path to the SQLite response store. See `ServerConfig.storePath`. */
  storePath?: string;
  /** Disable response persistence entirely. See `ServerConfig.disableStore`. */
  disableStore?: boolean;
  /**
   * Per-model waiter cap forwarded to `createServer`. Default 16; pass
   * `'unbounded'` for an explicitly uncapped embedded host.
   */
  maxQueueDepthPerModel?: number | 'unbounded';
  /**
   * Remove temp roots and temporary SSD caches left behind by hosts that were
   * killed without running `close()`. Default `true`; a supervisor that runs
   * several hosts under one pid namespace and wants to control the timing can
   * turn it off and call {@link sweepOrphanHostTempRoots} itself.
   */
  sweepOrphanTempRoots?: boolean;

  /** Test seam: replaces the native model loader. */
  loadModel?: (path: string, options?: LoadModelOptions) => Promise<LoadableModel>;
  /** Test seam: replaces the native load-free context estimate. */
  estimateContextWindow?: (
    path: string,
    modelType: string,
    options?: Qwen35LoadOptions & Pick<LoadModelOptions, 'autoDraftModelPath' | 'autoLoadDraft'>,
  ) => Promise<Qwen35ContextEstimate | null>;
  /** Test seam: replaces the verbose request logger. */
  attachLogger?: (server: Server, logDir: string) => Logger;
  /** Test seam: replaces the native residency keep-alive setter. */
  setResidencyKeepAlive?: (seconds: number) => void;
  /** Test seam: replaces the native sweep of crashed processes' temporary SSD caches. */
  sweepCacheLeftovers?: () => number;
  /** Test seam: replaces the native drain of the process-wide cold tier. */
  coldCacheDrain?: (timeoutMs: number) => boolean;
  /** Test seam: the clock of the shared flush deadline (`Date.now()`'s). */
  now?: () => number;
  /** Test seam: receives the SSD cache close line (`console.log`'s). */
  log?: (line: string) => void;
  /** Test seam: replaces the V8 collector that releases a dropped chat model; `null` = none. */
  collectGarbage?: Collector | null;
}

/** A loaded model with an SSD cache to close at a clean stop (qwen3_5 / qwen3_5_moe / qwen4_exp / hy_v4_flash). */
interface CacheClosingModel {
  closeCache(deadlineMs: number): Promise<boolean>;
}

function hasCacheToClose(model: unknown): model is CacheClosingModel {
  return typeof (model as Partial<CacheClosingModel> | undefined)?.closeCache === 'function';
}

export interface InferenceHost {
  /** Connectable base URL, e.g. `http://127.0.0.1:51234`. */
  url: string;
  /** The port actually bound (resolved, never `0`). */
  port: number;
  /** The host actually bound — the requested value, not the advertised one. */
  host: string;
  /** The resolved model discovery root. */
  modelsDir: string;
  /** Chat/decision inventory for existing chat pickers, alphabetical. A refresh replaces the three lists. */
  readonly models: DiscoveredModel[];
  readonly audioModels: DiscoveredAudioModel[];
  readonly rerankModels: DiscoveredReranker[];
  readonly imageModels: DiscoveredImageModel[];
  /** Name of the default model in models or audioModels; null only while there is no model at all. */
  readonly boundModel: string | null;
  /** Verbose log directory, or `null` when logging is off. */
  logDir: string | null;
  /** The resolved paged KV disk cache switch every load of this process reads. */
  persistPagedCache: boolean;
  /** The per-turn capture limits model loads read; `null` when the disk cache is off. */
  coldCapture: ColdCaptureBudget | null;
  /** Escape hatch for callers that need the registry, store, or raw `http.Server`. */
  server: ServerInstance;
  /** Current readiness snapshot — the same body `GET /health` returns. */
  health(): ServerHealth;
  /**
   * Make `name` the resident model, out of band (no HTTP request needed).
   *
   * Runs under the SAME brackets `ServerInstance.loadModel` uses — drains
   * suspended OUTSIDE the coordinator's exclusive writer slot — so it cannot
   * race the process-wide Metal allocator against in-flight inference, and
   * `/health` reports `loading` plus a `lastLoad` record labelled with `name`.
   *
   * It deliberately does NOT call `ServerInstance.loadModel` itself. That
   * helper only ever registers, never unregisters, so calling it per swap
   * would accumulate every model the user has ever picked in memory. The
   * single-resident swap controller is the thing that makes a swap a swap;
   * this method just wraps it in the right brackets.
   *
   * Rejects with {@link ModelNotFoundError} for an unknown name — the swap
   * controller would otherwise treat it as an alias for the current resident,
   * which is right for Claude Code's hardcoded `claude-haiku-*` but wrong for
   * a supervisor that asked for a specific model.
   *
   * Calls admitted before {@link close} begins are allowed to finish. Calls
   * made after shutdown begins reject with {@link InferenceHostClosedError}.
   */
  loadModel(name: string): Promise<void>;
  /**
   * Read the models folder again and serve what is in it now (`POST /v1/models/refresh`). Takes no load lock: a load,
   * a swap or a turn in progress goes on, and a loaded model that left the folder stays until the next swap or idle
   * release. Rejects, and changes nothing, when the folder could not be read in full; rejects too when
   * {@link InferenceHostOptions.onModelsChanged} failed. One scan at a time: calls made
   * during a scan share one more scan after it, which sees everything on disk when they called.
   */
  refreshModels(): Promise<void>;
  /**
   * The host's program is ready, and Standby is as `on` says now. When it is on, this loads the chat model in the
   * background. It is no part of the start: a supervisor waits only a short time for a host to be ready, and a load can
   * take longer.
   */
  wake(on: boolean): void;
  /**
   * Stop accepting new HTTP and out-of-band load work, wait for every
   * out-of-band load already admitted, close the loaded models' SSD caches
   * within one {@link FLUSH_MS} deadline (Splash `kFlush`), then dispose the
   * logger and temp root.
   * Idempotent and memoized; disposal steps are individually guarded so one
   * failure cannot strand the remaining steps.
   */
  close(opts?: CloseOptions): Promise<void>;
}

/** One scan of the models folder. */
interface ModelInventory {
  chat: DiscoveredModel[];
  audio: DiscoveredAudioModel[];
  rerank: DiscoveredReranker[];
  image: DiscoveredImageModel[];
}

/** The models a host can bind as its default. */
const bindable = (inventory: ModelInventory): Array<DiscoveredModel | DiscoveredAudioModel | DiscoveredReranker> => [
  ...inventory.chat,
  ...inventory.audio,
  ...inventory.rerank,
];

const entriesOf = (inventory: ModelInventory): Array<{ name: string }> => [...bindable(inventory), ...inventory.image];

/** The image pipeline runs on Apple silicon (Metal) and on Windows/Linux hosts with CUDA. */
export function runsImageModels(): boolean {
  if (process.platform === 'darwin') return process.arch === 'arm64';
  if (process.platform !== 'win32' && process.platform !== 'linux') return false;
  try {
    const read = (core as { getRuntimeCapabilities?: () => Partial<RuntimeCapabilities> }).getRuntimeCapabilities;
    if (typeof read !== 'function') return false;
    return read()?.backend === 'cuda';
  } catch {
    return false;
  }
}

const isChat = (entry: DiscoveredModel): boolean => familyDataFor(entry.modelType)?.kind !== 'decision';

/** The file system could not answer, as opposed to a folder that holds no valid model. */
function isReadFailure(error: unknown): boolean {
  for (let at = error; at instanceof Error; at = at.cause) {
    const { errno, code } = at as NodeJS.ErrnoException;
    if (errno !== undefined) return code !== 'ENOENT' && code !== 'ENOTDIR';
  }
  return false;
}

/** `failure` is the first folder that was left out; `unread` the first one that could not be read. */
async function scanModels(
  modelsDir: string,
): Promise<{ inventory: ModelInventory; failure: unknown; unread: unknown }> {
  let failure: unknown;
  let unread: unknown;
  const note = (error: unknown): void => {
    failure ??= error;
    if (isReadFailure(error)) unread ??= error;
  };
  const chat = await discoverModels(modelsDir, { onEntryFailure: note });
  const audio = await discoverAudioModels(modelsDir, note);
  const rerank = await discoverRerankers(modelsDir, note);
  const image = runsImageModels() ? await discoverImageModels(modelsDir, note) : [];
  const inventory = { chat, audio, rerank, image };
  const all = entriesOf(inventory);
  if (new Set(all.map((entry) => entry.name)).size !== all.length)
    throw new Error('A model declares conflicting capabilities');
  return { inventory, failure, unread };
}

/**
 * Start a local inference host.
 *
 * Throws {@link NoModelsDiscoveredError} / {@link ModelNotFoundError} /
 * {@link InsecureBindError} rather than exiting — a library cannot know
 * whether its caller is a CLI, a test, or an Electron main process. Front-ends
 * render those into their own messages.
 */
export async function createInferenceHost(opts: InferenceHostOptions = {}): Promise<InferenceHost> {
  validateRerankerFamilies(opts.reranker);
  resolveRerankLimits(opts.rerank);
  const host = opts.host ?? '127.0.0.1';
  // BEFORE the engine policy, the temp sweep and discovery — all of which
  // mutate state outside this function — so a refused start leaves nothing
  // behind. Resolved through `resolveAuthToken` rather than reading
  // `opts.authToken`, or `MLX_SERVER_AUTH_TOKEN=… mlx serve --host 0.0.0.0`
  // would be refused despite being fully protected.
  if (!isLoopbackBindHost(host) && resolveAuthToken(opts.authToken) === undefined) {
    throw new InsecureBindError(host);
  }
  // `[::1]` is valid URL-authority spelling and the security predicate accepts
  // it as loopback, but Node's listen host must be the bare literal. Normalize
  // only after the reachability gate, and only the exact safe form.
  const bindHost = normalizeLoopbackBindHost(host);
  if (opts.modelResidency !== undefined && !['capability', 'single'].includes(opts.modelResidency))
    throw new Error('modelResidency must be capability or single');
  const idleReleaseSeconds = opts.idleReleaseSeconds ?? DEFAULT_IDLE_RELEASE_SECONDS;
  if (!(idleReleaseSeconds > 0)) {
    throw new Error(`idleReleaseSeconds must be positive or Infinity; received ${String(idleReleaseSeconds)}`);
  }
  const persistOption = opts.persistPagedCache ?? PERSIST_PAGED_CACHE_DEFAULT;
  const persistPagedCache = resolvePersistPagedCache(persistOption);
  resolveCacheDisk({
    cacheDisk: opts.cacheDisk ?? 'auto',
    persistPagedCache,
    offByFlag: persistOption.flag === false,
    ...(opts.cacheDir !== undefined ? { cacheDir: opts.cacheDir } : {}),
  });

  // FIRST, before anything can touch the engine: the native side latches
  // these via `OnceLock` on first read, so a policy applied after a load has
  // silently done nothing.
  if (opts.enginePolicy !== undefined) applyEnginePolicy(opts.enginePolicy);
  process.env[PERSIST_PAGED_CACHE_ENV] = persistPagedCache ? '1' : '0';
  const coldCapture = resolveColdCapture(opts.persistWholePrompt === true, persistPagedCache);
  Object.assign(process.env, coldCapture.writes);
  // Splash keeps one value for both: the residency lapses and the weights go
  // after the same time without a request.
  (opts.setResidencyKeepAlive ?? setResidencyKeepAliveNative)(idleReleaseSeconds);

  // Reclaim roots left by hosts that never got to run `close()`. Best effort
  // and awaited only so a test can observe it; a failure here is not a reason
  // to refuse to start.
  if (opts.sweepOrphanTempRoots !== false) {
    await sweepOrphanHostTempRoots().catch(() => []);
    try {
      (opts.sweepCacheLeftovers ?? sweepCacheLeftoversNative)();
    } catch {
      /* the next start sweeps again */
    }
  }

  const modelsDir = resolveModelsDir(opts.modelsDir);
  const firstScan = await scanModels(modelsDir);
  let inventory = firstScan.inventory;
  const namesNow = (): string[] => entriesOf(inventory).map((entry) => entry.name);
  if (namesNow().length === 0) {
    // NoModelsDiscoveredError means "a completed scan found nothing". An INCOMPLETE scan's empty
    // result carries no such evidence, so the underlying I/O error propagates
    // instead and stays inside the supervisor's bounded crash retries.
    const incomplete = opts.allowEmpty === true ? firstScan.unread : firstScan.failure;
    if (incomplete !== undefined) throw incomplete;
    if (opts.allowEmpty !== true) throw new NoModelsDiscoveredError(modelsDir);
  }

  // Precedence: explicit option > ANTHROPIC_MODEL > discovered[0].
  const requestedModel = opts.model ?? process.env.ANTHROPIC_MODEL;
  if (requestedModel != null && namesNow().length > 0 && !namesNow().includes(requestedModel)) {
    throw new ModelNotFoundError(requestedModel, modelsDir, namesNow());
  }
  const pickBound = (): string | null => {
    const all = bindable(inventory);
    if (requestedModel != null && all.some((entry) => entry.name === requestedModel)) return requestedModel;
    return (inventory.chat.find(isChat) ?? all[0])?.name ?? null;
  };
  let boundModel = pickBound();

  // `undefined` means "you pick"; `0` means "the kernel picks and I will read
  // it back". Only the former needs the up-front probe.
  const requestedPort = opts.port ?? (await pickFreePort());

  // The swap controller needs the registry from the server instance, but the
  // server needs the controller's callbacks at construction. Bridge via a
  // late-bound holder: the callbacks capture `ctrlRef.current` by closure.
  const ctrlRef: { current: SwapController | null } = { current: null };
  const chatRef: { current: ChatSwapController | null } = { current: null };
  // Started once the port is known; loads before that are not timed.
  const samplerRef: { current: RuntimeSampler | null } = { current: null };
  const standbyRef: { current: Standby | null } = { current: null };
  const timedLoad = <T>(info: TimedLoadInfo<T>, load: () => Promise<T>): Promise<T> =>
    samplerRef.current === null ? load() : samplerRef.current.timedLoad(info, load);
  let acceptingHttpModelLoads = true;
  const activeHttpModelLoads = new Set<Promise<void>>();

  const trackHttpModelLoad = (load: () => Promise<void>): Promise<void> => {
    if (!acceptingHttpModelLoads) return Promise.reject(new InferenceHostClosedError());
    const operation = load();
    activeHttpModelLoads.add(operation);
    void operation.then(
      () => activeHttpModelLoads.delete(operation),
      () => activeHttpModelLoads.delete(operation),
    );
    return operation;
  };
  const resolveHttpModel = (name: string): Promise<void> =>
    trackHttpModelLoad(() => ctrlRef.current!.resolveModel(name));
  const imagesRef: { current: ((name: ImageModelName, speed: ImageSpeed) => Promise<void>) | null } = { current: null };
  const promptRewriterRef: { current: ((name: ImageModelName, task: ImageTask) => Promise<void>) | null } = {
    current: null,
  };
  const imageCapRef: { current: ImageCapability | null } = { current: null };

  const procStartedAt = reserveRuntimeStartedAt();
  const procKey = `${procStartedAt}-${process.pid}`;
  const serverConfig = {
    audio: opts.audio,
    rerank: opts.rerank,
    port: requestedPort,
    host: bindHost,
    procKey,
    resolveModel: resolveHttpModel,
    resolveImageModel: (name: ImageModelName, speed: ImageSpeed): Promise<void> =>
      trackHttpModelLoad(() => imagesRef.current!(name, speed)),
    hasPromptRewriter: (name: ImageModelName, task: ImageTask): boolean =>
      imageCapRef.current?.hasPromptRewriter(name, task) ?? false,
    resolvePromptRewriter: (name: ImageModelName, task: ImageTask): Promise<void> =>
      trackHttpModelLoad(() => promptRewriterRef.current!(name, task)),
    hasDiffusionHeadroom: (): boolean => imageCapRef.current?.hasDiffusionHeadroom() ?? true,
    reclaimDiffusionHeadroom: (signal?: AbortSignal): Promise<void> =>
      imageCapRef.current?.reclaimDiffusionHeadroom(signal) ?? Promise.resolve(),
    bindLoadedModel: (name: string): boolean =>
      acceptingHttpModelLoads && (ctrlRef.current?.bindLoadedAlias?.(name) ?? false),
    listModels: () => ctrlRef.current!.listModels(),
    idleReleaseMs: idleReleaseSeconds * 1000,
    releaseWeights: async () => {
      standbyRef.current?.unloaded();
      await server.registry.images.disposeAll();
      await chatRef.current!.releaseAll();
    },
    unloadModels: async (): Promise<string[]> => {
      standbyRef.current?.unloaded();
      const names = new Set(inventory.chat.map((m) => m.name).filter((name) => server.registry.getAny(name)));
      const resident = chatRef.current!.residentName();
      if (resident !== null) names.add(resident);
      const image = server.registry.images.resident;
      if (image !== null) names.add(image.name);
      for (const rewriter of server.registry.images.promptRewriters) names.add(rewriter.model);
      await server.registry.images.disposeAll();
      await chatRef.current!.releaseAll();
      return [...names];
    },
    refreshModels: () => refreshModels(),
    setStandby: (on: boolean) => standbyRef.current?.set(on),
    ...(opts.authToken !== undefined ? { authToken: opts.authToken } : {}),
    ...(opts.storePath !== undefined ? { storePath: opts.storePath } : {}),
    ...(opts.disableStore !== undefined ? { disableStore: opts.disableStore } : {}),
    ...(opts.maxQueueDepthPerModel !== undefined ? { maxQueueDepthPerModel: opts.maxQueueDepthPerModel } : {}),
    ...(opts.thinkingTokenBudget !== undefined ? { thinkingTokenBudget: opts.thinkingTokenBudget } : {}),
    ...(opts.thinkingCycleGuard !== undefined ? { thinkingCycleGuard: opts.thinkingCycleGuard } : {}),
    ...(opts.thinkingEndText !== undefined ? { thinkingEndText: opts.thinkingEndText } : {}),
    ...(opts.thinkingLevels !== undefined ? { thinkingLevels: opts.thinkingLevels } : {}),
    ...(opts.turnJournal !== undefined ? { turnJournal: opts.turnJournal } : {}),
  };
  const server = await createServer(serverConfig);
  const collectGarbage = opts.collectGarbage;
  const releaser = createModelReleaser(collectGarbage === undefined ? {} : { resolve: () => collectGarbage });
  server.registry.setBindingReleaseListener(() => releaser.released());

  // Wrap the loader so `pagedModelTypes` families get `use_block_paged_cache:
  // true` injected via a temp-dir clone with a patched config.json. The temp
  // root is named after our pid so a SIGKILLed host's root can be reclaimed by
  // the next host's startup sweep — see `temp-root.ts`.
  const pagedConfigOverrides = new PagedConfigOverrideManager({
    modelTypes: opts.pagedModelTypes ?? [],
    tempDirPrefix: hostTempDirPrefix(),
  });
  const loadModelFn = opts.loadModel ?? loadModelNative;
  const loadModelPagedAware = async (path: string, entry: DiscoveredModel): Promise<LoadableModel> => {
    // Resolve against the source directory before creating the paged config overlay.
    // The host's explicit draft option would otherwise bypass automatic-DFlash2 capability gating.
    // Inkling2, Hy4-flash, Qwen3.8-Flash-Next (`qwen4_exp`), and Muse-Glimmer (`muse_glimmer`)
    // support soft fallback on bad/OOM auto-discovered companions via `autoDraftModelPath`,
    // keeping explicit `draftModelPath` strictly user-supplied. For Inkling2 / Hy4-flash /
    // Qwen4-exp, forward ONLY an external `modelsDir != parent(modelPath)` companion (or any
    // source-dir companion if `pagedConfigOverrides` cloned the model into a temp dir); for
    // Muse-Glimmer, route its variant-matched `-assistant` or `draft/` companion through
    // `autoDraftModelPath` so native soft-fallback tries the matched variant before siblings.
    const nativeAutoDraftFamily =
      entry.modelType === 'inkling2' ||
      entry.modelType === 'hy_v4_flash' ||
      entry.modelType === 'qwen4_exp' ||
      entry.modelType === 'muse_glimmer';
    const autoDraftSupported = supportsAutomaticDFlash2(entry.modelType);
    const externalAutoDraft = !autoDraftSupported
      ? undefined
      : entry.modelType === 'inkling2'
        ? findExternalInkling2DFlash2Draft(path, modelsDir)
        : entry.modelType === 'hy_v4_flash'
          ? findExternalHy4Dfly2Draft(path, modelsDir)
          : entry.modelType === 'qwen4_exp'
            ? findExternalQwen4DFlash2Draft(path, modelsDir)
            : entry.modelType === 'muse_glimmer'
              ? findDFlash2Draft(path, 'muse_glimmer', modelsDir)
              : undefined;
    const draftModelPath =
      nativeAutoDraftFamily || !autoDraftSupported ? undefined : findDFlash2Draft(path, entry.modelType, modelsDir);
    const loadCompanionDraft = autoDraftSupported ? undefined : false;
    const resolvedPath = await pagedConfigOverrides.resolve(path, entry.modelType, undefined, loadCompanionDraft);
    const autoDraftModelPath =
      externalAutoDraft ??
      (autoDraftSupported && resolvedPath !== path
        ? entry.modelType === 'inkling2'
          ? (() => {
              const discovered = findDFlash2Draft(path, 'inkling2', modelsDir);
              return discovered !== undefined && isDFlash2Companion(discovered) ? discovered : undefined;
            })()
          : entry.modelType === 'hy_v4_flash'
            ? findHy4Dfly2Draft(path, modelsDir)
            : entry.modelType === 'qwen4_exp'
              ? findDFlash2Draft(path, 'qwen4_exp', modelsDir)
              : undefined
        : undefined);
    // A muse_glimmer .gguf resolve leased the prepared asset dir; that
    // reference is this attempt's. A successful load keeps the lazy
    // tokenizer/template assets protected for the model's lifetime — a failed
    // one must give it back, or each retry leaves another lease protecting
    // those assets from stale/debris cleanup until process exit.
    const leasedDir = pagedConfigOverrides.claimPreparedLease(resolvedPath);
    const hy4UnpairedTarget =
      entry.modelType === 'hy_v4_flash' &&
      autoDraftModelPath === undefined &&
      findHy4Dfly2Draft(path, modelsDir) === undefined;
    const options: LoadModelOptions = {
      ...(autoDraftModelPath !== undefined ? { autoDraftModelPath } : {}),
      ...(draftModelPath !== undefined ? { draftModelPath } : {}),
      ...(nativeAutoDraftFamily && (!autoDraftSupported || hy4UnpairedTarget) ? { autoLoadDraft: false } : {}),
      ...filterFamilyLoadOptions(entry.modelType, opts),
    };
    try {
      // The chat load plans its context from the memory that is free now.
      await server.registry.images.disposeAll();
      const loaded = await timedLoad(
        {
          model: entry.name,
          modelType: String(entry.modelType),
          capability: familyDataFor(entry.modelType)?.kind === 'decision' ? 'decision' : 'chat',
          path: resolvedPath,
          warmupOf: readWarmupReport,
          residencyOf: readResidency,
        },
        () => (Object.keys(options).length === 0 ? loadModelFn(resolvedPath) : loadModelFn(resolvedPath, options)),
      );
      if (isChat(entry)) standbyRef.current?.loaded(entry.name);
      return loaded;
    } catch (error) {
      if (leasedDir !== undefined) releaseNativeGgufLease(leasedDir);
      throw error;
    }
  };
  const estimates = startContextEstimates(
    modelsDir,
    opts.estimateContextWindow ?? nativeContextEstimate(),
    (entry) =>
      pagedConfigOverrides.resolve(
        entry.path,
        entry.modelType,
        undefined,
        supportsAutomaticDFlash2(entry.modelType) ? undefined : false,
      ),
    (resolvedPath) => pagedConfigOverrides.claimPreparedLease(resolvedPath),
    {
      ...(opts.kvFormat !== undefined ? { kvFormat: opts.kvFormat } : {}),
      ...(opts.maxMemoryBytes !== undefined ? { maxMemoryBytes: opts.maxMemoryBytes } : {}),
      ...(opts.maxContextTokens !== undefined ? { maxContextTokens: opts.maxContextTokens } : {}),
      ...(opts.cacheDisk !== undefined ? { cacheDisk: opts.cacheDisk } : {}),
    },
    // A load that plans from live memory frees the loaded model first: beside one the estimate is far too small.
    (entry) =>
      familyDataFor(entry.modelType)?.loadsAlone !== true ||
      chatRef.current === null ||
      chatRef.current.residentName() === null,
  );
  estimates.list(inventory.chat);
  const chatController = makeSwapController(
    inventory.chat,
    server.registry,
    loadModelPagedAware,
    boundModel ?? undefined,
    (name) => estimates.get(name),
    opts.uncappedOutput,
  );
  chatRef.current = chatController;
  const audioLoader = opts.loadAudioModel ?? loadAudioModel;
  const rerankLoader =
    opts.loadRerankModel ??
    ((entry: DiscoveredReranker) => loadRerankModel(entry, familyLoadOptions(opts.reranker, entry.modelType)));
  const images = imageCapability({
    entries: () => inventory.image,
    registry: server.registry,
    load: (entry, speed, offload) =>
      timedLoad(
        {
          model: entry.name,
          modelType: 'qwen_image',
          capability: 'image',
          path: entry.files.transformer!,
        },
        () => (opts.loadImagePipeline ?? loadImagePipeline)(entry, speed, offload),
      ),
    loadPromptRewriter: (entry, task, loadOptions) =>
      timedLoad(
        {
          model: `${entry.name} (${task === 'create' ? 'PE-T2I' : 'PE-I2I'})`,
          modelType: 'qwen3_5',
          capability: 'image',
          path: task === 'create' ? entry.files.promptRewriterCreate! : entry.files.promptRewriterEdit!,
        },
        () => (opts.loadPromptRewriter ?? loadImagePromptRewriter)(entry, task, loadOptions),
      ),
    releaseChat: async () => {
      await chatController.releaseAll();
      resolveClearCache()();
    },
    persistPagedCache: persistPagedCache && opts.cacheDisk !== '0',
    ...(opts.cacheDisk !== undefined ? { cacheDisk: opts.cacheDisk } : {}),
    ...(persistPagedCache && opts.cacheDisk !== '0' && opts.cacheDir !== undefined ? { cacheDir: opts.cacheDir } : {}),
    ...(opts.imageMemory !== undefined ? { memory: opts.imageMemory } : {}),
  });
  imageCapRef.current = images;
  const adapters = [
    chatCapability(chatController, server.registry),
    ...audioCapabilities(
      () => inventory.audio,
      server.registry,
      (entry) =>
        timedLoad({ model: entry.name, modelType: entry.modelType, capability: 'audio', path: entry.path }, () =>
          audioLoader(entry),
        ),
    ),
    rerankCapability(
      () => inventory.rerank,
      server.registry,
      (entry) =>
        timedLoad(
          { model: entry.name, modelType: String(entry.modelType), capability: 'rerank', path: entry.path },
          () => rerankLoader(entry),
        ),
    ),
    images,
  ];
  const controller = withCapabilityModels(adapters, opts.modelResidency ?? 'capability');
  ctrlRef.current = controller;
  imagesRef.current = async (name, speed) => {
    if (opts.modelResidency === 'single') for (const other of adapters) if (other !== images) await other.disposeAll();
    await images.resolve(name, speed);
  };
  promptRewriterRef.current = async (name, task) => {
    if (opts.modelResidency === 'single') for (const other of adapters) if (other !== images) await other.disposeAll();
    await images.resolvePromptRewriter(name, task);
  };

  // Attach AFTER `createServer` so the wrapper sees every incoming request,
  // including the `GET /v1/models` a client fires on startup.
  //
  // By this point the socket is bound and `ctrlRef.current` is wired, so the
  // endpoint already answers real requests. `attachLogger` opens with a
  // synchronous `mkdirSync`, which throws on an unwritable `--log-dir`; without
  // this rollback the rejection would strand a fully working inference server
  // with no handle left to close it. Every caller in this repo exits the
  // process on failure, so the leak is only reachable by an in-process
  // embedder — which is exactly who this module is for.
  let logger: Logger | null = null;
  if (opts.logDir !== undefined) {
    try {
      logger = (opts.attachLogger ?? defaultAttachLogger)(server.server, opts.logDir);
    } catch (err) {
      // Mirror `close()`'s order and its independent guards, and rethrow the
      // ORIGINAL failure — a secondary close error must not mask the EACCES
      // that actually explains what went wrong.
      try {
        await server.close();
      } catch {
        /* already down, or a socket refused to die; fall through */
      }
      // A forced close destroys sockets, not the async handler promises
      // `http.createServer` discarded. Close resolver admission only after
      // the server has finished its graceful window, then drain any lazy load
      // that was already inside the controller before removing its temp files.
      acceptingHttpModelLoads = false;
      await Promise.allSettled(activeHttpModelLoads);
      try {
        await pagedConfigOverrides.cleanup();
      } catch {
        /* the startup sweep of the next host will reclaim it */
      }
      throw err;
    }
  }

  const address = server.server.address();
  const boundPort = address !== null && typeof address === 'object' ? address.port : requestedPort;

  // `closeStarted` is an admission latch, checked and flipped synchronously:
  // once close() returns its promise no later out-of-band load can join this
  // set. The operations themselves retain the normal coordinator/controller
  // ordering; shutdown only observes their promises and never takes a lock
  // they need, so queued swaps can drain without deadlocking against close.
  let closeStarted = false;
  const activeHostLoads = new Set<Promise<void>>();
  let closePromise: Promise<void> | null = null;

  /** `onModelsChanged` took the list as it is. */
  let told = true;
  const rescan = async (): Promise<void> => {
    // The scanners read a folder that is not there as an empty one. Its disk can also go, or come back, during the
    // scan; then the folder is another one, or none, at the end.
    const before = await stat(modelsDir);
    const { inventory: next, unread } = await scanModels(modelsDir);
    const after = await stat(modelsDir);
    if (after.dev !== before.dev || after.ino !== before.ino)
      throw new Error(`The models folder ${modelsDir} was replaced while it was read.`);
    if (unread !== undefined) throw unread;
    // Synchronous to the end of the change: no request sees half of it, and nothing follows a close.
    if (closeStarted) throw new InferenceHostClosedError();
    if (JSON.stringify(next) !== JSON.stringify(inventory)) {
      inventory = next;
      // The default stays while it is listed, but a model of another kind gives way to the first chat model.
      const chats = next.chat.filter(isChat);
      if (!(chats.length > 0 ? chats : bindable(next)).some((m) => m.name === boundModel)) boundModel = pickBound();
      estimates.list(next.chat);
      chatController.setModels(next.chat, boundModel ?? undefined);
      told = false;
    }
    if (told) return;
    await opts.onModelsChanged?.(inventory.chat);
    told = true;
  };
  let scanning: Promise<void> | null = null;
  let scanAfter: Promise<void> | null = null;
  const refreshModels = (): Promise<void> => {
    if (closeStarted) return Promise.reject(new InferenceHostClosedError());
    if (scanning === null) {
      const run = rescan().finally(() => {
        scanning = null;
      });
      scanning = run;
      return run;
    }
    scanAfter ??= scanning
      .catch(() => undefined)
      .then(() => {
        scanAfter = null;
        return refreshModels();
      });
    return scanAfter;
  };

  // Splash `flushRestorePoints` under `kFlush`: one deadline for every loaded
  // model's cache in turn, then the process tier of the other families. A
  // model thread still busy past the deadline is not waited for.
  const now = opts.now ?? Date.now;
  const closeCaches = async (): Promise<void> => {
    const deadline = now() + FLUSH_MS;
    const models = new Set<CacheClosingModel>();
    for (const { id } of server.registry.list()) {
      const model = server.registry.get(id);
      if (hasCacheToClose(model)) models.add(model);
    }
    let flushed = 0;
    let late = 0;
    let failed = 0;
    for (const model of models) {
      const remaining = Math.max(0, deadline - now());
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        const done = await Promise.race([
          model.closeCache(deadline),
          new Promise<false>((resolveTimer) => {
            timer = setTimeout(() => resolveTimer(false), remaining);
            timer.unref?.();
          }),
        ]);
        if (done) flushed += 1;
        else late += 1;
      } catch {
        /* a cache that fails to close loses its waiting points, as a crash would */
        failed += 1;
      } finally {
        clearTimeout(timer);
      }
    }
    if (models.size > 0) {
      const parts = [`${flushed} of ${models.size} flushed`];
      if (late > 0) parts.push(`${late} not flushed in time`);
      if (failed > 0) parts.push(`${failed} failed`);
      (opts.log ?? console.log)(`[mlx] SSD cache close: ${parts.join(', ')}`);
    }
    try {
      (opts.coldCacheDrain ?? coldCacheDrainNative)(Math.max(0, deadline - now()));
    } catch {
      /* best effort, as the per-model closes */
    }
  };

  const loadModel = (name: string, isWanted?: () => boolean): Promise<void> => {
    if (closeStarted) return Promise.reject(new InferenceHostClosedError());
    const assertListed = (): void => {
      if (!namesNow().includes(name)) throw new ModelNotFoundError(name, modelsDir, namesNow());
    };
    try {
      assertListed();
    } catch (error) {
      return Promise.reject(error);
    }
    // Same nesting as `runGuardedModelLoad`: the drain suspension must be
    // OUTSIDE the writer lock so the armed `clearCache()` timer cannot fire
    // while we are parked waiting for the lock. The HTTP path takes the
    // locks in this same order, so the two can never deadlock against each
    // other on the controller's internal serialization.
    const operation = server.withSuspendedDrains(async () => {
      await server.modelWork.withModelLoad(() => {
        // The wait can be long, and a refresh can take the name off the list meanwhile.
        assertListed();
        if (isWanted !== undefined && (closeStarted || !isWanted())) return;
        return controller.resolveModel(name);
      }, name);
    });
    activeHostLoads.add(operation);
    // Use a two-arm `then`, rather than an ignored `finally()` promise:
    // cleanup must not manufacture an unhandled rejection when the caller
    // legitimately observes a failed load through `operation`.
    void operation.then(
      () => activeHostLoads.delete(operation),
      () => activeHostLoads.delete(operation),
    );
    return operation;
  };

  const standby = createStandby({
    on: opts.standby === true,
    apply: (on) => {
      (opts.setResidencyKeepAlive ?? setResidencyKeepAliveNative)(on ? Infinity : idleReleaseSeconds);
      server.weights?.keep(on ? () => standbyRef.current?.idle() : null);
    },
    resident: () => chatController.residentName(),
    isDisplaced: () => server.registry.images.resident !== null,
    startModel: async () => {
      const name = (await opts.standbyModel?.(inventory.chat)) ?? boundModel;
      return inventory.chat.find((entry) => entry.name === name && isChat(entry))?.name ?? null;
    },
    load: loadModel,
    ...(opts.log !== undefined ? { log: opts.log } : {}),
  });
  standbyRef.current = standby;

  const sampler = startRuntimeSampler({
    registry: server.registry,
    health: () => server.health(),
    models: () => inventory.chat,
    startedAt: procStartedAt,
    host: {
      kind: opts.hostKind ?? 'embedded',
      port: boundPort,
      persistPagedCache,
      coldCapture: coldCapture.budget,
      cacheDir: opts.cacheDir ?? null,
    },
  });
  samplerRef.current = sampler;

  return {
    url: hostUrl(host, boundPort),
    port: boundPort,
    host,
    modelsDir,
    get models() {
      return inventory.chat;
    },
    get audioModels() {
      return inventory.audio;
    },
    get rerankModels() {
      return inventory.rerank;
    },
    get imageModels() {
      return inventory.image;
    },
    get boundModel() {
      return boundModel;
    },
    logDir: logger?.logDir ?? null,
    persistPagedCache,
    coldCapture: coldCapture.budget,
    server,
    health: () => server.health(),

    loadModel: (name) => loadModel(name),

    wake: (on) => {
      standby.set(on);
      standby.wake();
    },

    refreshModels,

    close(closeOpts?: CloseOptions): Promise<void> {
      if (closePromise !== null) return closePromise;

      // Flip the latch and snapshot in the same synchronous turn. Every call
      // in the snapshot was fully admitted before shutdown; no later call can
      // race into the set after this point.
      closeStarted = true;
      estimates.stop();
      const admittedHostLoads = [...activeHostLoads];

      closePromise = (async (): Promise<void> => {
        // Every step is independently guarded: a server that fails to close
        // must still leave the log streams ended and the temp root
        // reclaimed. The temp root is the only one of the three that leaks
        // OUTSIDE this process.
        try {
          await server.close(closeOpts);
        } catch {
          /* already down, or a socket refused to die; fall through */
        }
        // A forced server close destroys request sockets but does not await
        // the async handler promises. Stop any handler that has not reached
        // the resolver from starting a late load, then snapshot resolver calls
        // already inside the controller. Direct calls were closed and
        // snapshotted synchronously above; both groups can now drain without
        // shutdown holding a coordinator/controller lock they need.
        acceptingHttpModelLoads = false;
        const admittedHttpModelLoads = [...activeHttpModelLoads];
        // `allSettled` preserves cleanup when either kind of loader rejects;
        // the original operation still carries that error to its caller.
        await Promise.allSettled([...admittedHostLoads, ...admittedHttpModelLoads]);
        await closeCaches();
        // Out-of-band capability loads admitted before close may finish after
        // their HTTP service drained. Dispose every late resident even if one
        // capability's cleanup fails.
        let disposalError: unknown;
        // Join idle decision threads before the MLX allocator shuts down.
        // A forced close can leave a request holding the reader lock. Let
        // its final lease trigger disposal without waiting on a writer lock.
        try {
          for (const { id } of server.registry.decisions.list()) {
            server.registry.unregister(id, { dispose: true });
          }
          await server.registry.settleModelDisposals();
        } catch (error) {
          disposalError ??= error;
        }
        for (const [kind, capability] of [
          ['audio', server.registry.audio],
          ['rerank', server.registry.rerank],
          ['image', server.registry.images],
        ] as const) {
          try {
            if (capability.list().length || (kind === 'image' && server.registry.images.promptRewriter !== null))
              await server.modelWork.withModelLoad(() => capability.disposeAll(), `host ${kind} shutdown`);
          } catch (error) {
            disposalError ??= error;
          }
        }
        try {
          await sampler.stop();
        } catch {
          /* telemetry is best effort; never block shutdown */
        }
        // Only once nothing is still serving. The logger writes a request's
        // record from that request's `finish` handler, so ending the streams
        // first both drops the record and — with no `error` listener — makes
        // the write fatal. `attachLogger` guards the second half; this
        // ordering is what preserves the first.
        if (logger !== null) {
          try {
            await logger.close();
          } catch {
            /* logging is best effort; never block shutdown */
          }
        }
        try {
          await pagedConfigOverrides.cleanup();
        } catch {
          /* the startup sweep of the next host will reclaim it */
        }
        if (disposalError) throw disposalError;
      })();
      return closePromise;
    },
  };
}

/**
 * The native load-free estimate of an entry's family: qwen4_exp has its own
 * memory plan (a streamed expert store), so the qwen3_5 estimator never prices
 * it. Every qwen4_exp turn (AR or MTP) takes its one window, which is the
 * estimate. qwen4_exp takes `draftModelPath`, `kvFormat`, `maxMemoryBytes`,
 * `maxContextTokens` and `cacheDisk`: the load sets its state staging aside only while its SSD
 * cache is on, so the estimate must decide that as the load does. `hy_v4_flash`,
 * `inkling2`, and `nemochonk` have no load-free estimate: their entries keep the
 * `--max-context` count or the trained window until the load reports its own.
 */
export function nativeContextEstimate(
  qwen35: typeof estimateQwen35ContextWindow = estimateQwen35ContextWindow,
  qwen4Exp: typeof estimateQwen4ExpContextWindow = estimateQwen4ExpContextWindow,
): NonNullable<InferenceHostOptions['estimateContextWindow']> {
  return async (path, modelType, options) => {
    if (modelType === 'qwen3_5' || modelType === 'qwen3_5_moe') return qwen35(path, modelType, options);
    if (modelType === 'nemochonk') return null;
    if (modelType !== 'qwen4_exp') return null;
    const { kvFormat: qwen4Kv, ...qwen4Base } = filterFamilyLoadOptions('qwen4_exp', options);
    const qwen4Options: Qwen4ExpLoadOptions = {
      ...qwen4Base,
      ...(qwen4Kv === 'int8' || qwen4Kv === 'bf16' ? { kvFormat: qwen4Kv } : {}),
      ...(options?.autoDraftModelPath !== undefined ? { autoDraftModelPath: options.autoDraftModelPath } : {}),
      ...(options?.autoLoadDraft !== undefined ? { autoLoadDraft: options.autoLoadDraft } : {}),
    };
    const estimate = await qwen4Exp(path, Object.keys(qwen4Options).length === 0 ? null : qwen4Options);
    return estimate == null ? null : { windowTokens: estimate.windowTokens, bound: estimate.bound };
  };
}

interface ContextEstimates {
  get(name: string): number | undefined;
  /** Prices the entries that are new since the last call and forgets those that left. */
  list(models: readonly DiscoveredModel[]): void;
  stop(): void;
}

/**
 * The window a load of each entry whose family takes `--max-memory` would serve, priced
 * from its memory plan before it loads (`/v1/models` shows it until the
 * load's own window replaces it). One estimate at a time, in the background:
 * a GGUF's first estimate prepares its asset directory. A failed estimate, and an entry
 * `canPrice` refuses when its turn comes, leaves the trained window. With `--max-context` a family that takes it
 * shows that count until its estimate lands: Splash serves exactly that
 * many tokens or does not start.
 */
function startContextEstimates(
  modelsDir: string,
  estimate: NonNullable<InferenceHostOptions['estimateContextWindow']>,
  resolvePath: (entry: DiscoveredModel) => Promise<string>,
  claimPreparedLease: (resolvedPath: string) => string | undefined,
  options: Pick<Qwen35LoadOptions, 'maxMemoryBytes' | 'maxContextTokens' | 'cacheDisk'> & {
    kvFormat?: 'fp8' | 'int8' | 'bf16';
  },
  canPrice: (entry: DiscoveredModel) => boolean,
): ContextEstimates {
  const windows = new Map<string, number>();
  const { maxContextTokens } = options;
  let listed = new Map<string, DiscoveredModel>();
  const waiting: DiscoveredModel[] = [];
  let running = false;

  const price = async (entry: DiscoveredModel): Promise<void> => {
    const nativeAutoDraftFamily =
      entry.modelType === 'inkling2' ||
      entry.modelType === 'hy_v4_flash' ||
      entry.modelType === 'qwen4_exp' ||
      entry.modelType === 'muse_glimmer';
    const autoDraftSupported = supportsAutomaticDFlash2(entry.modelType);
    let window: number | undefined;
    let leasedDir: string | undefined;
    try {
      const externalAutoDraft = !autoDraftSupported
        ? undefined
        : entry.modelType === 'qwen4_exp'
          ? findExternalQwen4DFlash2Draft(entry.path, modelsDir)
          : entry.modelType === 'muse_glimmer'
            ? findDFlash2Draft(entry.path, 'muse_glimmer', modelsDir)
            : undefined;
      const draftModelPath =
        nativeAutoDraftFamily || !autoDraftSupported
          ? undefined
          : findDFlash2Draft(entry.path, entry.modelType, modelsDir);
      // Price the directory the load reads (the paged overlay's clone).
      const path = await resolvePath(entry);
      leasedDir = claimPreparedLease(path);
      const autoDraftModelPath =
        externalAutoDraft ??
        (entry.modelType === 'qwen4_exp' && autoDraftSupported && path !== entry.path
          ? findDFlash2Draft(entry.path, 'qwen4_exp', modelsDir)
          : undefined);
      const { kvFormat: optKv, ...restOptions } = options;
      const result = await estimate(path, entry.modelType, {
        ...restOptions,
        ...(optKv === 'int8' || optKv === 'bf16' ? { kvFormat: optKv } : {}),
        ...(autoDraftModelPath !== undefined ? { autoDraftModelPath } : {}),
        ...(draftModelPath !== undefined ? { draftModelPath } : {}),
        ...(nativeAutoDraftFamily && !autoDraftSupported ? { autoLoadDraft: false } : {}),
      });
      if (result == null) return;
      window = result.windowTokens;
    } catch {
      // A load reports the same failure with its plan.
    } finally {
      if (leasedDir !== undefined) releaseNativeGgufLease(leasedDir);
    }
    if (listed.get(entry.name)?.path !== entry.path) return;
    if (window === undefined) windows.delete(entry.name);
    else windows.set(entry.name, window);
  };
  const run = async (): Promise<void> => {
    running = true;
    for (let entry = waiting.shift(); entry !== undefined; entry = waiting.shift()) {
      if (listed.get(entry.name)?.path === entry.path && canPrice(entry)) await price(entry);
    }
    running = false;
  };

  return {
    get: (name) => windows.get(name),
    list(models) {
      const before = listed;
      listed = new Map(models.map((entry) => [entry.name, entry]));
      for (const [name, entry] of before) if (listed.get(name)?.path !== entry.path) windows.delete(name);
      for (const entry of models) {
        if (before.get(entry.name)?.path === entry.path) continue;
        const family = familyDataFor(entry.modelType);
        if (maxContextTokens != null && family?.acceptsMaxContext === true) windows.set(entry.name, maxContextTokens);
        if (family?.acceptsMaxMemory === true) waiting.push(entry);
      }
      if (!running) void run();
    },
    stop() {
      waiting.length = 0;
    },
  };
}

export { discoverModels, type DiscoveredModel } from './discover.js';
export { DECODE_SHARE_ERROR, DEFAULT_DECODE_SHARE, parseDecodeShare } from './decode-share.js';
export { DEFAULT_IDLE_RELEASE_SECONDS, IDLE_RELEASE_ERROR, idleReleaseText, parseIdleRelease } from './idle-release.js';
export { MAX_CONTEXT_ERROR, MAX_CONTEXT_TOKENS, MAX_YARN_CONTEXT_TOKENS, parseMaxContext } from './max-context.js';
export { AGENT_HOST_THINKING, parseThinkingEndText, THINKING_END_TEXT_MAX } from './agent-thinking.js';
export {
  canonicalizeDefaultEffortForFingerprint,
  levelsFor,
  reasoningEffortsFor,
  thinkingFor,
  type CheckpointEffortOption,
  type FamilyLevels,
  type LevelSetting,
  type ReasoningEffortRow,
} from './thinking-levels.js';
export { MAX_MEMORY_ERROR, parseMaxMemory } from './max-memory.js';
export {
  CACHE_DIR_ERROR,
  MAX_CACHE_DISK_ERROR,
  parseCacheDir,
  parseMaxCacheDisk,
  resolveCacheDisk,
  type CacheDiskArgs,
  type ResolvedCacheDisk,
} from './cache-disk.js';
export {
  COLD_CAPTURE_BLOCKS_ENV,
  COLD_CAPTURE_BUDGET_MS_ENV,
  parseCaptureEnv,
  parsePersistEnv,
  PERSIST_CACHE_CONFLICT_ERROR,
  PERSIST_PAGED_CACHE_DEFAULT,
  PERSIST_PAGED_CACHE_ENV,
  PERSIST_WHOLE_PROMPT_FLAG,
  persistPagedCacheFlag,
  resolveColdCapture,
  resolvePersistPagedCache,
  WHOLE_PROMPT_CAPTURE_BLOCKS,
  WHOLE_PROMPT_CAPTURE_BUDGET_MS,
  type ColdCaptureBudget,
  type PersistPagedCache,
} from './persist-cache.js';
export {
  applyEnginePolicy,
  engineEnvFor,
  ENGINE_POLICY_ENV_VARS,
  LAUNCHER_ENGINE_POLICY,
  type EnginePolicy,
} from './env-policy.js';
export { attachLogger, resolveLogDir, type Logger } from './logger.js';
export { bracketHost, hostUrl, isLoopbackBindHost, pickFreePort } from './net.js';
export { resolveMlxNodeHome, resolveModelsDir } from './paths.js';
export { makeSwapController, type SwapController } from './swap.js';
export {
  hostTempDirPrefix,
  isProcessAlive,
  sweepOrphanHostTempRoots,
  HOST_TEMP_DIR_STEM,
  type SweepOrphanTempRootsOptions,
} from './temp-root.js';
