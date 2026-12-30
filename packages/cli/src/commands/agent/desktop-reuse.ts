/**
 * Discover and reuse a running Portato Desktop inference engine
 * (`~/.mlx-node/desktop/inference.json`) so `mlx delegate` and `mlx agent`
 * share its already-loaded model weights, KV prefix cache, and live metrics
 * instead of spawning a duplicate `mlx serve` per invocation.
 */

import { readdirSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { request as httpRequest } from 'node:http';
import { join, resolve } from 'node:path';

import { agentConfigDir } from '@mlx-node/agent/paths';
import { readDesktopEndpoint, type DesktopEndpoint } from '@mlx-node/server/host/desktop-endpoint';
import { resolvePersistPagedCache } from '@mlx-node/server/host/persist-cache';
import { parse as parseToml } from 'smol-toml';

import {
  agentModelArg,
  hasSessionResumeArg,
  sessionResumeIdArg,
  type AgentArgScan,
  type PersistedGrokDefault,
} from './args.js';

/** Minimal authenticated `/health` shape needed to verify liveness and pick a resident model. */
export interface DesktopHealthSnapshot {
  pid: number;
  status?: string;
  models: {
    resident: string[];
  };
  unhealthyModels?: { id: string }[];
}

export interface DesktopReuseResult {
  /** Base URL including `/v1`, ready for `GROK_*_BASE_URL`. */
  serveUrl: string;
  serveToken: string;
  modelId: string;
  resident: boolean;
  remoteName?: string;
}

export type DesktopReuseFailureCode =
  | 'standalone-override'
  | 'conflicting-endpoints'
  | 'not-running'
  | 'remote-desktop'
  | 'no-models'
  | 'unhealthy'
  | 'model-not-found'
  | 'session-model-unknown'
  | 'preload-failed';

export type DesktopReuseOutcome =
  | ({ ok: true } & DesktopReuseResult)
  | { ok: false; code: DesktopReuseFailureCode; reason: string };

export interface ResolveDesktopReuseOptions {
  scan: AgentArgScan;
  persisted?: PersistedGrokDefault;
  env?: Readonly<Record<string, string | undefined>>;
  agentHome?: string;
  cwd?: string;
  readEndpoint?: () => Promise<DesktopEndpoint | null>;
  probeHealth?: (endpoint: DesktopEndpoint) => Promise<DesktopHealthSnapshot | null>;
  preloadModel?: (endpoint: DesktopEndpoint, modelId: string) => Promise<boolean>;
}

const HEALTH_PROBE_TIMEOUT_MS = 2_000;
const PRELOAD_TIMEOUT_MS = 5 * 60 * 1_000;
const MAX_HEALTH_BODY_BYTES = 256 * 1024;

const ENDPOINT_OVERRIDE_KEYS: ReadonlySet<string> = new Set([
  'models_list_url',
  'models_endpoint',
  'models_base_url',
  'cli_chat_proxy_base_url',
  'xai_api_base_url',
  'feedback_base_url',
  'trace_upload_url',
  'managed_config_url',
]);

function valueHasEndpointOverride(value: unknown, insideEndpoints = false): boolean {
  if (typeof value !== 'object' || value === null) return false;
  if (Array.isArray(value)) {
    return value.some((item) => valueHasEndpointOverride(item, insideEndpoints));
  }
  for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
    if (insideEndpoints && ENDPOINT_OVERRIDE_KEYS.has(key)) return true;
    if (key === 'endpoints' && valueHasEndpointOverride(child, true)) return true;
    if (valueHasEndpointOverride(child, false)) return true;
  }
  return false;
}

/**
 * Parse a TOML config file with `smol-toml` and check for any `endpoints`
 * table (root or nested under e.g. `version_overrides`) that overrides catalog
 * or inference URLs. In `mlx-agent`, TOML `[endpoints]` entries override env
 * vars and would receive `XAI_API_KEY`. Fails closed on unparseable TOML.
 */
function tomlHasEndpointOverrides(text: string): boolean {
  let parsed: Record<string, unknown>;
  try {
    parsed = parseToml(text);
  } catch {
    return true;
  }
  return valueHasEndpointOverride(parsed);
}

/**
 * Check whether on-disk `mlx-agent` TOML config files override `[endpoints]`
 * URLs (which take precedence over env vars in `mlx-agent` and could send the
 * shared Desktop bearer token off-device).
 */
export function hasConflictingAgentEndpointsConfig(
  agentHome: string = agentConfigDir(),
  cwd: string = process.cwd(),
): boolean {
  const paths = [
    join(agentHome, 'config.toml'),
    join(agentHome, 'managed_config.toml'),
    join(agentHome, 'requirements.toml'),
    join(cwd, '.mlx-agent', 'config.toml'),
    ...(process.platform !== 'win32' ? ['/etc/grok/managed_config.toml', '/etc/grok/requirements.toml'] : []),
  ];
  for (const filePath of paths) {
    let text: string;
    try {
      text = readFileSync(filePath, 'utf8');
    } catch {
      continue;
    }
    if (tomlHasEndpointOverrides(text)) return true;
  }
  return false;
}

function nonEnvModelsDirOverrideNames(scan: AgentArgScan, env: Readonly<Record<string, string | undefined>>): string[] {
  const overrides: string[] = [];
  if (scan.modelsDir !== undefined) overrides.push('--models-dir');
  if (scan.trace) overrides.push('--trace');
  if (scan.traceDir !== undefined) overrides.push('--trace-dir');
  if (scan.kvFormat !== undefined) overrides.push('--kv-format');
  if (scan.maxMemoryBytes !== undefined) overrides.push('--max-memory');
  if (scan.maxContextTokens !== undefined) overrides.push('--max-context');
  if (scan.decodeShare !== undefined) overrides.push('--decode-share');
  if (scan.idleReleaseSeconds !== undefined) overrides.push('--idle-release');
  if (!resolvePersistPagedCache(scan.persistPagedCache, env)) {
    overrides.push(scan.persistPagedCache.flag === false ? '--no-persist-cache' : 'MLX_PERSIST_PAGED_CACHE=0');
  }
  if (scan.cacheDisk !== undefined) overrides.push('--max-cache-disk');
  if (scan.cacheDir !== undefined) overrides.push('--cache-dir');
  return overrides;
}

/**
 * List the standalone engine flags or env overrides (`MLX_MODELS_DIR`,
 * `MLX_PERSIST_PAGED_CACHE=0`) that cannot be applied to an already-running
 * Desktop inference host.
 */
export function standaloneServerOverrideNames(
  scan: AgentArgScan,
  env: Readonly<Record<string, string | undefined>> = process.env,
): string[] {
  const overrides = nonEnvModelsDirOverrideNames(scan, env);
  if (typeof env.MLX_MODELS_DIR === 'string' && env.MLX_MODELS_DIR.trim() !== '') {
    // Keep MLX_MODELS_DIR adjacent to --models-dir for consistent diagnostics.
    const insertAt = scan.modelsDir !== undefined ? 1 : 0;
    overrides.splice(insertAt, 0, 'MLX_MODELS_DIR');
  }
  return overrides;
}

function normalizeDirForCompare(dir: string, cwd: string): string {
  const resolved = resolve(cwd, dir);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

function canonicalDirForCompare(dir: string, cwd: string): string | null {
  try {
    const resolved = resolve(cwd, dir);
    const real = realpathSync.native(resolved);
    return process.platform === 'win32' ? real.toLowerCase() : real;
  } catch {
    return null;
  }
}

function sameDirectoryPath(a: string, b: string, cwd: string): boolean {
  if (normalizeDirForCompare(a, cwd) === normalizeDirForCompare(b, cwd)) return true;
  const realA = canonicalDirForCompare(a, cwd);
  const realB = canonicalDirForCompare(b, cwd);
  return realA !== null && realB !== null && realA === realB;
}

/**
 * Explicit standalone engine flags or env overrides (`MLX_MODELS_DIR`,
 * `MLX_PERSIST_PAGED_CACHE=0`) cannot be applied to an already-running Desktop
 * inference host, so honor them by spawning a standalone `mlx serve`.
 */
export function hasStandaloneServerOverrides(
  scan: AgentArgScan,
  env: Readonly<Record<string, string | undefined>> = process.env,
): boolean {
  return standaloneServerOverrideNames(scan, env).length > 0;
}

/**
 * Read `current_model_id` from a saved session's `summary.json` under
 * `<agentHome>/sessions/<cwd>/<sessionId>/summary.json`. Returns `null` when
 * the session ID is invalid, missing, ambiguous across multiple cwd folders,
 * or records no model ID.
 */
export function readSavedSessionModel(agentHome: string, sessionId: string): string | null {
  if (
    sessionId === '' ||
    sessionId === '.' ||
    sessionId === '..' ||
    sessionId.includes('/') ||
    sessionId.includes('\\') ||
    sessionId.includes('\0')
  ) {
    return null;
  }
  const sessionsRoot = join(agentHome, 'sessions');
  let cwdEntries: string[];
  try {
    cwdEntries = readdirSync(sessionsRoot);
  } catch {
    return null;
  }
  let foundModel: string | null = null;
  let matches = 0;
  for (const cwdEntry of cwdEntries) {
    const summaryPath = join(sessionsRoot, cwdEntry, sessionId, 'summary.json');
    let isFile = false;
    try {
      isFile = statSync(summaryPath).isFile();
    } catch {
      continue;
    }
    if (!isFile) continue;
    matches += 1;
    if (matches > 1) return null;
    try {
      const parsed: unknown = JSON.parse(readFileSync(summaryPath, 'utf8'));
      if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
        const model = (parsed as Record<string, unknown>).current_model_id;
        if (typeof model === 'string' && model.trim() !== '') {
          foundModel = model;
        }
      }
    } catch {
      return null;
    }
  }
  return foundModel;
}

function isLoopbackHost(hostname: string): boolean {
  return hostname === '127.0.0.1' || hostname === '::1' || hostname === '[::1]' || hostname === 'localhost';
}

function parseHealthSnapshot(raw: string): DesktopHealthSnapshot | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const rec = parsed as Record<string, unknown>;
  if (typeof rec.pid !== 'number' || !Number.isInteger(rec.pid) || rec.pid <= 0) return null;
  const models = rec.models;
  if (typeof models !== 'object' || models === null || Array.isArray(models)) return null;
  const resident = (models as Record<string, unknown>).resident;
  if (!Array.isArray(resident) || !resident.every((m) => typeof m === 'string')) return null;
  const rawUnhealthy = rec.unhealthyModels;
  const unhealthyModels: { id: string }[] = [];
  if (Array.isArray(rawUnhealthy)) {
    for (const item of rawUnhealthy) {
      if (typeof item === 'object' && item !== null && !Array.isArray(item)) {
        const id = (item as Record<string, unknown>).id;
        if (typeof id === 'string') unhealthyModels.push({ id });
      }
    }
  }
  return {
    pid: rec.pid,
    ...(typeof rec.status === 'string' ? { status: rec.status } : {}),
    models: { resident },
    ...(unhealthyModels.length > 0 ? { unhealthyModels } : {}),
  };
}

/**
 * Probe the Desktop inference sidecar's authenticated `GET /health` endpoint
 * directly over loopback `node:http` (unaffected by HTTP_PROXY env vars).
 */
export function probeDesktopHealth(
  endpoint: DesktopEndpoint,
  timeoutMs: number = HEALTH_PROBE_TIMEOUT_MS,
): Promise<DesktopHealthSnapshot | null> {
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(endpoint.url);
  } catch {
    return Promise.resolve(null);
  }
  if (parsedUrl.protocol !== 'http:' || !isLoopbackHost(parsedUrl.hostname)) {
    return Promise.resolve(null);
  }

  return new Promise((resolve) => {
    let settled = false;
    const done = (value: DesktopHealthSnapshot | null): void => {
      if (settled) return;
      settled = true;
      resolve(value);
    };

    const req = httpRequest(
      {
        hostname: parsedUrl.hostname,
        port: parsedUrl.port ? Number(parsedUrl.port) : 80,
        path: '/health',
        method: 'GET',
        headers: {
          authorization: `Bearer ${endpoint.token}`,
          accept: 'application/json',
        },
        timeout: timeoutMs,
      },
      (res) => {
        if (res.statusCode !== 200) {
          res.resume();
          done(null);
          return;
        }
        const chunks: Buffer[] = [];
        let total = 0;
        res.on('data', (chunk: Buffer) => {
          total += chunk.length;
          if (total > MAX_HEALTH_BODY_BYTES) {
            req.destroy();
            done(null);
            return;
          }
          chunks.push(chunk);
        });
        res.on('end', () => {
          const snapshot = parseHealthSnapshot(Buffer.concat(chunks).toString('utf8'));
          if (!snapshot) {
            done(null);
            return;
          }
          // Local sidecar health must belong to the published PID.
          if (snapshot.pid !== endpoint.pid) {
            done(null);
            return;
          }
          done(snapshot);
        });
        res.on('error', () => done(null));
      },
    );

    req.on('timeout', () => {
      req.destroy();
      done(null);
    });
    req.on('error', () => done(null));
    req.end();
  });
}

/**
 * Warm a cold model on Desktop's inference host via `POST /v1/messages/count_tokens`
 * (the same path Portato's own `selectModel` uses) so the model is resident and
 * `/v1/models` advertises its real loaded context window before `mlx-agent` boots.
 */
export function preloadDesktopModel(
  endpoint: DesktopEndpoint,
  modelId: string,
  timeoutMs: number = PRELOAD_TIMEOUT_MS,
): Promise<boolean> {
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(endpoint.url);
  } catch {
    return Promise.resolve(false);
  }
  if (parsedUrl.protocol !== 'http:' || !isLoopbackHost(parsedUrl.hostname)) {
    return Promise.resolve(false);
  }

  const payload = JSON.stringify({ model: modelId, messages: [{ role: 'user', content: '.' }] });

  return new Promise((resolve) => {
    let settled = false;
    const done = (ok: boolean): void => {
      if (settled) return;
      settled = true;
      resolve(ok);
    };

    const req = httpRequest(
      {
        hostname: parsedUrl.hostname,
        port: parsedUrl.port ? Number(parsedUrl.port) : 80,
        path: '/v1/messages/count_tokens',
        method: 'POST',
        headers: {
          authorization: `Bearer ${endpoint.token}`,
          'content-type': 'application/json',
          'content-length': Buffer.byteLength(payload),
        },
        timeout: timeoutMs,
      },
      (res) => {
        res.resume();
        res.on('end', () => done(res.statusCode === 200));
        res.on('error', () => done(false));
      },
    );

    req.on('timeout', () => {
      req.destroy();
      done(false);
    });
    req.on('error', () => done(false));
    req.end(payload);
  });
}

/**
 * Attempt to attach to a running Portato Desktop inference engine, returning
 * either the resolved endpoint/model or a structured reason explaining why
 * attachment was skipped or refused.
 */
export async function resolveDesktopReuseOutcome(opts: ResolveDesktopReuseOptions): Promise<DesktopReuseOutcome> {
  const env = opts.env ?? process.env;
  const cwd = opts.cwd ?? process.cwd();
  const overrides = nonEnvModelsDirOverrideNames(opts.scan, env);
  if (overrides.length > 0) {
    return {
      ok: false,
      code: 'standalone-override',
      reason: `Cannot attach to Portato Desktop with standalone server override(s): ${overrides.join(', ')}.`,
    };
  }

  const resolvedAgentHome = opts.agentHome ?? agentConfigDir(env);
  if (hasConflictingAgentEndpointsConfig(resolvedAgentHome, cwd)) {
    return {
      ok: false,
      code: 'conflicting-endpoints',
      reason:
        'Cannot attach to Portato Desktop while [endpoints] overrides are set in mlx-agent config.toml or requirements.toml.',
    };
  }

  const endpoint = await (opts.readEndpoint ?? readDesktopEndpoint)();
  if (!endpoint) {
    return {
      ok: false,
      code: 'not-running',
      reason: 'Portato Desktop is not running. Start Portato Desktop so mlx delegate workers share one loaded model.',
    };
  }
  // Never silently route local CLI prompts off-device when Desktop is connected to a remote engine.
  if (endpoint.remote !== undefined) {
    return {
      ok: false,
      code: 'remote-desktop',
      reason: `Portato Desktop is connected to remote engine "${endpoint.remote.name}". Switch Portato Desktop to a local engine and retry.`,
    };
  }

  // Portato's bundled `~/.mlx-node/bin/mlx` wrapper exports `MLX_MODELS_DIR`
  // whenever the user configures a custom Models Folder in Desktop settings.
  // Allow Desktop reuse only when the endpoint publishes its exact `modelsDir`
  // and `MLX_MODELS_DIR` matches it; refuse mismatches and legacy endpoints
  // without `modelsDir` so `MLX_MODELS_DIR` is never silently ignored.
  const envModelsDir = typeof env.MLX_MODELS_DIR === 'string' ? env.MLX_MODELS_DIR.trim() : '';
  if (envModelsDir !== '') {
    if (endpoint.modelsDir === undefined) {
      return {
        ok: false,
        code: 'standalone-override',
        reason:
          'Cannot attach to Portato Desktop while MLX_MODELS_DIR is set because this Portato Desktop build does not publish its models folder. Update and restart Portato Desktop, or unset MLX_MODELS_DIR.',
      };
    }
    if (!sameDirectoryPath(envModelsDir, endpoint.modelsDir, cwd)) {
      return {
        ok: false,
        code: 'standalone-override',
        reason: 'Cannot attach to Portato Desktop with standalone server override(s): MLX_MODELS_DIR.',
      };
    }
  }

  const chatModels = endpoint.models.filter((m) => m.kind !== 'decision');
  if (chatModels.length === 0) {
    return {
      ok: false,
      code: 'no-models',
      reason: 'Portato Desktop has no local chat models available. Download a model in Portato Desktop and retry.',
    };
  }

  const health = await (opts.probeHealth ?? probeDesktopHealth)(endpoint);
  if (!health) {
    return {
      ok: false,
      code: 'not-running',
      reason:
        'Portato Desktop inference host is not responding. Ensure Portato Desktop is running and ready, then retry.',
    };
  }
  // Do not attach to a Desktop host reporting error status or failed resident workers.
  if (health.status === 'error' || (health.unhealthyModels !== undefined && health.unhealthyModels.length > 0)) {
    return {
      ok: false,
      code: 'unhealthy',
      reason: 'Portato Desktop inference host is unhealthy. Check Portato Desktop and retry.',
    };
  }

  const chatNames = new Set(chatModels.map((m) => m.name));
  const availableList = [...chatNames].join(', ');
  const explicitModel = agentModelArg(opts.scan.passthrough);

  let modelId: string | undefined;
  if (explicitModel !== undefined) {
    if (!chatNames.has(explicitModel)) {
      return {
        ok: false,
        code: 'model-not-found',
        reason: `Model "${explicitModel}" is not available in Portato Desktop (available: ${availableList}).`,
      };
    }
    modelId = explicitModel;
  } else if (hasSessionResumeArg(opts.scan.passthrough)) {
    // When resuming/continuing a session without an explicit `-m`, validate the
    // saved session's model against Desktop's catalog before attaching.
    const resumeId = sessionResumeIdArg(opts.scan.passthrough);
    const savedModel = resumeId !== undefined ? readSavedSessionModel(resolvedAgentHome, resumeId) : null;
    if (savedModel === null) {
      return {
        ok: false,
        code: 'session-model-unknown',
        reason: `Cannot determine the saved model for this session. Pass -m <model> (available in Portato Desktop: ${availableList}).`,
      };
    }
    if (!chatNames.has(savedModel)) {
      return {
        ok: false,
        code: 'model-not-found',
        reason: `Session "${resumeId}" uses model "${savedModel}", which is not available in Portato Desktop (available: ${availableList}). Pass -m <model> to override.`,
      };
    }
    modelId = savedModel;
  } else {
    // 1. Prefer an already-resident chat model to avoid evicting loaded weights.
    modelId = health.models.resident.find((name) => chatNames.has(name));
    // 2. Otherwise fall back to persisted CLI default if Desktop serves it.
    if (modelId === undefined && opts.persisted?.modelId !== undefined && chatNames.has(opts.persisted.modelId)) {
      modelId = opts.persisted.modelId;
    }
    // 3. Otherwise Desktop's last-used startModel if available.
    if (modelId === undefined && endpoint.startModel !== undefined && chatNames.has(endpoint.startModel)) {
      modelId = endpoint.startModel;
    }
    // 4. Otherwise first chat model Desktop advertises.
    modelId ??= chatModels[0]!.name;
  }

  let resident = health.models.resident.includes(modelId);
  if (!resident) {
    const loaded = await (opts.preloadModel ?? preloadDesktopModel)(endpoint, modelId);
    if (!loaded) {
      return {
        ok: false,
        code: 'preload-failed',
        reason: `Portato Desktop failed to load model "${modelId}". Check Portato Desktop and retry.`,
      };
    }
    resident = true;
  }

  return {
    ok: true,
    serveUrl: `${endpoint.url}/v1`,
    serveToken: endpoint.token,
    modelId,
    resident,
  };
}

/**
 * Attempt to attach to a running Desktop inference engine.
 *
 * Returns `null` when Desktop is unavailable or cannot serve the request
 * (letting `mlx agent` fall back to standalone `mlx serve`).
 */
export async function resolveDesktopReuse(opts: ResolveDesktopReuseOptions): Promise<DesktopReuseResult | null> {
  const outcome = await resolveDesktopReuseOutcome(opts);
  if (!outcome.ok) return null;
  const { ok: _ok, ...result } = outcome;
  return result;
}
