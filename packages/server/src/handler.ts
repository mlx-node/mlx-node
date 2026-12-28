/** Composable `(req, res)` handler for node:http — usable standalone or mounted into an existing server. */

import type { IncomingMessage, ServerResponse } from 'node:http';

import type { ResponseStore } from '@mlx-node/core';
import type { ReasoningEffortOption } from '@mlx-node/lm/family-data';

import { AudioService, AUDIO_EXPOSE_HEADERS, type AudioServiceOptions } from './audio-service.js';
import { hasCredential, isAuthorized, sendUnauthorized } from './auth.js';
import type { MemoryReleaseAnswer } from './endpoints/memory-release.js';
import { sendInternalError } from './errors.js';
import { createHealthReporter, type ServerHealth } from './health.js';
import type { ReasoningEffortRow } from './host/thinking-levels.js';
import type { IdleSweeper } from './idle-sweeper.js';
import { ImageService } from './image-service.js';
import { ModelWorkCoordinator } from './model-work-coordinator.js';
import type { PerfMetricsRegistry } from './perf-metrics-registry.js';
import type { ModelRegistry } from './registry.js';
import { RerankService, type RerankServiceOptions } from './rerank-service.js';
import { requestPathname, routeRequest } from './router.js';
import type { TurnJournal } from './turn-journal.js';

/**
 * Routes reachable WITHOUT a token when one is configured.
 *
 * A supervisor has to poll liveness before it can be handed a token (it may
 * be the thing that generates it). Everything served here is scrubbed to
 * `{ status, uptimeMs, pid }` by the router when the caller is
 * unauthenticated — see `toMinimalHealth`.
 *
 * `/` is included because it is a pure liveness stub: the router answers it
 * with a constant `{ service: 'mlx-node' }` and reads no state, so there is
 * nothing to leak. Claude Code issues `HEAD /` before its first request — it
 * does send `x-api-key`, so it would pass the check anyway, but gating a
 * contentless probe would 401 every other client's liveness check for no
 * security gain.
 */
const UNAUTHENTICATED_PATHS = new Set(['/', '/health', '/v1/health', '/healthz', '/readyz']);

/**
 * Entry in the list returned by `GET /v1/models`. Matches the shape
 * `ModelRegistry.list()` produces — exported so callers that supply a
 * custom `listModels` callback (e.g. `mlx launch claude` discovering
 * every model on disk) can build entries without importing internals.
 */
export interface PublicModelEntry {
  id: string;
  object: 'model';
  created: number;
  owned_by: string;
  /**
   * Optional enrichment read by Grok Build's `/v1/models` prefetch
   * (`parse_remote_model_value` accepts both camelCase and snake_case).
   * `api_backend` picks the wire protocol — our router serves
   * `/v1/messages` (Anthropic) and `/v1/responses` (OpenAI), never
   * `/v1/chat/completions`. Grok defaults an unstamped entry to
   * chat_completions, so hosts must always pin one — `"messages"` is the
   * path `mlx launch claude` already exercises.
   */
  context_window?: number;
  /** Splash names; the served window once the model is loaded, else the trained window. */
  max_model_len?: number;
  context_length?: number;
  /** Only for a list asked with `auto_compact_tokens` (`host/auto-compact.ts`): where the agent compacts this model. */
  auto_compact_threshold_percent?: number;
  api_backend?: 'messages' | 'responses';
  model_family?: string;
  supports_images?: boolean;
  /** Body cap of the Anthropic routes; the agent keeps its resent history under it. */
  max_request_bytes?: number;
  /**
   * Ordered reasoning-effort levels accepted by this model on `/v1/messages`
   * (`extra_body.reasoning_effort`) and `/v1/responses` (`reasoning.effort`).
   * Read by `mlx-agent` (`grok-build`) together with `owned_by: "mlx-node"` to
   * enable `--reasoning-effort` / `/effort` and forward `extra_body.reasoning_effort`.
   * Omitted for models that do not support reasoning effort.
   */
  reasoning_efforts?: readonly ReasoningEffortOption[];
  /** The model without its packaging; a paired Mac's model picker groups its rows by it. */
  base?: string;
  /** The build of that model, unique inside one base. */
  variant?: string;
  format?: 'gguf' | 'mlx';
  modality?: 'audio' | 'text' | 'image';
  task?: 'asr' | 'tts' | 'rerank' | 'text-to-image' | 'image-to-image';
  capabilities?: Record<string, unknown>;
  /** With `thinkingLevels`: the family's thinking levels, which the agent offers as its reasoning effort option. */
  reasoningEfforts?: ReasoningEffortRow[];
}

export interface HandlerOptions {
  audio?: AudioService;
  rerank?: RerankService;
  images?: ImageService;
  rerankOptions?: RerankServiceOptions;
  audioOptions?: AudioServiceOptions;
  /**
   * Enable CORS headers.
   *
   * Default: `true` when no `authToken` is set (historical behaviour), and
   * `false` once one is — `Access-Control-Allow-Origin: *` on a
   * token-protected server would invite any web page to spend a leaked token
   * from the user's browser. An explicit value always wins.
   */
  cors?: boolean;
  /** Response store for previous_response_id support. */
  store?: ResponseStore | null;
  /**
   * Retention (seconds) stamped as `expires_at` when committing a response row.
   * When omitted, the endpoint falls back to its own default (see `responses.ts`
   * and `ServerConfig.responseRetentionSec`).
   */
  responseRetentionSec?: number;
  /**
   * Optional idle sweeper. Forwarded to `routeRequest` so that the
   * inference endpoints (`/v1/responses` + `/v1/messages`) can bracket
   * their native-model dispatch with `beginRequest()` / `endRequest()`.
   *
   * Note: the begin/end hooks are DELIBERATELY scoped to the inference
   * endpoints — wrapping every HTTP call (OPTIONS preflights,
   * `/v1/models`, `/v1/health`, 404s) would let purely observational
   * traffic keep the allocator pinned forever.
   */
  idleSweeper?: IdleSweeper | null;
  /**
   * Optional async callback invoked by `/v1/messages` before it looks
   * the model up in the registry. The callback should register the
   * model on demand; on return, the endpoint does `registry.get(name)`
   * and 404s if still unresolved.
   */
  resolveModel?: (name: string) => Promise<void>;
  /** See `ServerConfig.bindLoadedModel`. */
  bindLoadedModel?: (name: string) => boolean;
  /**
   * Coordinates process-wide MLX work so lazy model loads / warmups do not
   * overlap live inference on another model.
   */
  modelWorkCoordinator?: ModelWorkCoordinator;
  /**
   * Optional override for `GET /v1/models`. When provided, that endpoint
   * returns this list instead of `registry.list()`.
   */
  listModels?: () => PublicModelEntry[];
  /** Backs `POST /v1/models/unload`: unloads the resident chat models and returns their names. */
  unloadModels?: () => Promise<string[]>;
  /** Backs `POST /v1/models/refresh`: reads the models on this device again; rejects when it could not. */
  refreshModels?: () => Promise<void>;
  /**
   * Shared secret required on every route except `/health` and `/v1/health`.
   *
   * `undefined` (the default) disables the gate entirely and is byte-for-byte
   * identical to the pre-auth behaviour: no header is inspected, no
   * `WWW-Authenticate` is emitted, and CORS keeps its `true` default.
   *
   * Accepted as `x-api-key: <token>` (checked first — Anthropic clients send
   * it) or `authorization: Bearer <token>` (scheme case-insensitive).
   */
  authToken?: string;
  /**
   * Builds the `/health` body. Supplied by `createServer` so the HTTP
   * endpoint and `ServerInstance.health()` share one uptime origin. When
   * omitted, `createHandler` builds its own reporter from `registry`,
   * `idleSweeper` and `modelWorkCoordinator`.
   */
  health?: () => ServerHealth;
  /** See `ServerConfig.thinkingTokenBudget`. */
  thinkingTokenBudget?: number;
  /** See `ServerConfig.thinkingCycleGuard`. */
  thinkingCycleGuard?: boolean;
  /** See `ServerConfig.thinkingEndText`. */
  thinkingEndText?: string;
  /** See `ServerConfig.thinkingLevels`. */
  thinkingLevels?: boolean;
  /** See `ServerConfig.turnJournal`. */
  turnJournal?: TurnJournal;
  /** Serves `POST /v1/memory/release`; supplied by `createServer` when it can release the weights. */
  releaseMemory?: () => Promise<MemoryReleaseAnswer>;
  /** Backs `POST /v1/memory/standby`: keeps the chat model in memory, or lets the idle release free it. */
  setStandby?: (on: boolean) => void;
  /** Per-session perf-metrics toggle registry for `POST /v1/debug/perf-metrics`; defaults to `registry.perfMetrics`. */
  perfMetrics?: PerfMetricsRegistry;
}

export function createHandler(
  registry: ModelRegistry,
  options?: HandlerOptions,
): (req: IncomingMessage, res: ServerResponse) => Promise<void> {
  const authToken = options?.authToken;
  // CORS defaults follow the auth posture; an explicit value still wins.
  const cors = options?.cors ?? authToken === undefined;
  const store = options?.store ?? null;
  const responseRetentionSec = options?.responseRetentionSec;
  const idleSweeper = options?.idleSweeper ?? null;
  const resolveModel = options?.resolveModel;
  const modelWorkCoordinator = options?.modelWorkCoordinator ?? new ModelWorkCoordinator(registry.queueDepthLimit);
  const listModels = options?.listModels;
  const unloadModels = options?.unloadModels;
  const health =
    options?.health ?? createHealthReporter({ registry, idleSweeper, modelWorkCoordinator: modelWorkCoordinator });

  const audio =
    options?.audio ??
    new AudioService(
      { registry, coordinator: modelWorkCoordinator, idleSweeper, resolveModel, listModels },
      options?.audioOptions,
    );

  const rerank =
    options?.rerank ??
    new RerankService(
      { registry, coordinator: modelWorkCoordinator, idleSweeper, resolveModel, listModels },
      options?.rerankOptions,
    );
  const images =
    options?.images ?? new ImageService({ registry, coordinator: modelWorkCoordinator, idleSweeper, listModels });

  return async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    // The guard spans the WHOLE listener, not just `routeRequest`. `http.createServer`
    // discards the returned promise, so anything that escapes here is an unhandled
    // rejection — and Node's default `--unhandled-rejections=throw` turns that into
    // process death. A crash-by-request is the one failure a request handler must
    // not have, so nothing before the routing call gets to be outside the try either.
    try {
      if (cors) {
        res.setHeader('Access-Control-Allow-Origin', '*');
        res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
        res.setHeader('Access-Control-Expose-Headers', AUDIO_EXPOSE_HEADERS);
        res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization, x-api-key, anthropic-version');

        if (req.method === 'OPTIONS') {
          res.writeHead(204);
          res.end();
          return;
        }
      }

      // Single auth choke point. `routeRequest` is called from exactly one
      // place (below), so no route can be added that bypasses this.
      //
      // `authToken === undefined` short-circuits before any header is touched:
      // an unprotected server behaves exactly as it did before auth existed.
      let authenticated = true;
      if (authToken !== undefined) {
        authenticated = isAuthorized(req, authToken);
        if (!authenticated) {
          // Host-independent: see `requestPathname`. Building the base from the
          // `Host` header threw on `Host: [`, from a branch only an
          // UNAUTHENTICATED request reaches — so enabling auth was what made the
          // server killable by anyone who could open the socket.
          const path = requestPathname(req);
          // `/health` degrades to a liveness-only body instead of 401 — but
          // ONLY when no credential was offered. A caller who presented a
          // WRONG token gets the 401 it needs to notice the typo.
          if (!UNAUTHENTICATED_PATHS.has(path) || hasCredential(req)) {
            sendUnauthorized(res);
            return;
          }
        }
      }

      // Returning the promise lets tests await the full lifecycle including
      // post-`res.end()` bookkeeping (e.g. `SessionRegistry.adopt`). `http.createServer`
      // ignores the return value, so this is transparent to production callers.
      await routeRequest(
        req,
        res,
        registry,
        store,
        responseRetentionSec,
        idleSweeper,
        resolveModel,
        listModels,
        modelWorkCoordinator,
        {
          health,
          authenticated,
          audio,
          rerank,
          images,
          unloadModels,
          ...(options?.refreshModels !== undefined ? { refreshModels: options.refreshModels } : {}),
          ...(options?.bindLoadedModel !== undefined ? { bindLoadedModel: options.bindLoadedModel } : {}),
          thinkingTokenBudget: options?.thinkingTokenBudget,
          thinkingCycleGuard: options?.thinkingCycleGuard,
          thinkingEndText: options?.thinkingEndText,
          ...(options?.thinkingLevels === true ? { thinkingLevels: true } : {}),
          ...(options?.turnJournal !== undefined ? { turnJournal: options.turnJournal } : {}),
          ...(options?.releaseMemory !== undefined ? { releaseMemory: options.releaseMemory } : {}),
          ...(options?.setStandby !== undefined ? { setStandby: options.setStandby } : {}),
          perfMetrics: options?.perfMetrics ?? registry.perfMetrics,
        },
      );
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Internal server error';
      if (!res.headersSent) {
        sendInternalError(res, message);
      } else {
        res.end();
      }
    }
  };
}
