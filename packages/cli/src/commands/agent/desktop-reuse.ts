/**
 * Discover and reuse a running Portato Desktop inference engine
 * (`~/.mlx-node/desktop/inference.json`) so `mlx delegate` and `mlx agent`
 * share its already-loaded model weights, KV prefix cache, and live metrics
 * instead of spawning a duplicate `mlx serve` per invocation.
 */

import { readFileSync } from 'node:fs';
import { request as httpRequest } from 'node:http';
import { join } from 'node:path';

import { agentConfigDir } from '@mlx-node/agent/paths';
import { readDesktopEndpoint, type DesktopEndpoint } from '@mlx-node/server/host/desktop-endpoint';
import { resolvePersistPagedCache } from '@mlx-node/server/host/persist-cache';

import { agentModelArg, hasSessionCarrierArg, type AgentArgScan, type PersistedGrokDefault } from './args.js';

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

/**
 * Scan a TOML config file (plain line scanner, no regex) for an `[endpoints]`
 * section that overrides catalog or inference URLs. In `mlx-agent`, TOML
 * `[endpoints]` entries override env vars and would receive `XAI_API_KEY`.
 */
function tomlHasEndpointOverrides(text: string): boolean {
  let inEndpoints = false;
  let start = 0;
  while (start <= text.length) {
    let end = text.indexOf('\n', start);
    if (end === -1) end = text.length;
    const rawLine = text.slice(start, end);
    start = end + 1;

    // Strip `#` comments outside quotes.
    let line = '';
    let quote: '"' | "'" | null = null;
    for (let i = 0; i < rawLine.length; i++) {
      const ch = rawLine[i]!;
      if (quote !== null) {
        if (ch === '\\' && quote === '"' && i + 1 < rawLine.length) {
          line += ch + rawLine[++i]!;
          continue;
        }
        if (ch === quote) quote = null;
        line += ch;
      } else if (ch === '"' || ch === "'") {
        quote = ch;
        line += ch;
      } else if (ch === '#') {
        break;
      } else {
        line += ch;
      }
    }

    const trimmed = line.trim();
    if (trimmed === '') continue;
    if (trimmed.startsWith('[')) {
      const close = trimmed.indexOf(']');
      if (close !== -1) {
        const header = trimmed.slice(1, close).trim();
        inEndpoints = header === 'endpoints' || header.startsWith('endpoints.');
      }
      continue;
    }
    const eq = trimmed.indexOf('=');
    if (eq <= 0) continue;
    const key = trimmed.slice(0, eq).trim();
    if (inEndpoints && ENDPOINT_OVERRIDE_KEYS.has(key)) return true;
    if (key.startsWith('endpoints.')) {
      const sub = key.slice('endpoints.'.length).trim();
      if (ENDPOINT_OVERRIDE_KEYS.has(sub)) return true;
    }
  }
  return false;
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
    join(agentHome, 'requirements.toml'),
    join(cwd, '.mlx-agent', 'config.toml'),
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

/**
 * Explicit standalone engine flags or env overrides (`MLX_MODELS_DIR`,
 * `MLX_PERSIST_PAGED_CACHE=0`) cannot be applied to an already-running Desktop
 * inference host, so honor them by spawning a standalone `mlx serve`.
 */
export function hasStandaloneServerOverrides(
  scan: AgentArgScan,
  env: Readonly<Record<string, string | undefined>> = process.env,
): boolean {
  const envModelsDir = env.MLX_MODELS_DIR;
  return (
    scan.modelsDir !== undefined ||
    (typeof envModelsDir === 'string' && envModelsDir.trim() !== '') ||
    scan.trace ||
    scan.traceDir !== undefined ||
    scan.kvFormat !== undefined ||
    scan.maxMemoryBytes !== undefined ||
    scan.maxContextTokens !== undefined ||
    scan.decodeShare !== undefined ||
    scan.idleReleaseSeconds !== undefined ||
    !resolvePersistPagedCache(scan.persistPagedCache, env) ||
    scan.cacheDisk !== undefined ||
    scan.cacheDir !== undefined
  );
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
 * Attempt to attach to a running Desktop inference engine.
 *
 * When the caller omitted `-m`/`--model`, prefers a chat model that is already
 * resident in the Desktop engine so no model swap or duplicate weight load
 * occurs. If the selected model is currently cold on Desktop (e.g. standby /
 * idle-released or an explicit `-m` switch), preloads it via `count_tokens`
 * before launching `mlx-agent` so `/v1/models` returns its real loaded context
 * window. Falls back to `null` (standalone `mlx serve`) when Desktop is not
 * running, remote, unreachable, fails to load, lacks the requested model, or
 * standalone server flags / cache opt-outs were given.
 */
export async function resolveDesktopReuse(opts: ResolveDesktopReuseOptions): Promise<DesktopReuseResult | null> {
  if (hasStandaloneServerOverrides(opts.scan, opts.env)) return null;
  // When resuming/continuing a session without an explicit `-m`, `withDefaultModel`
  // leaves the session's saved model intact; keep the standalone path instead of
  // attaching to Desktop without validating that Desktop serves the saved model.
  const explicitModel = agentModelArg(opts.scan.passthrough);
  if (explicitModel === undefined && hasSessionCarrierArg(opts.scan.passthrough)) return null;
  if (hasConflictingAgentEndpointsConfig(opts.agentHome, opts.cwd)) return null;

  const endpoint = await (opts.readEndpoint ?? readDesktopEndpoint)();
  if (!endpoint) return null;
  // Never silently route local CLI prompts off-device when Desktop is connected to a remote engine.
  if (endpoint.remote !== undefined) return null;

  const chatModels = endpoint.models.filter((m) => m.kind !== 'decision');
  if (chatModels.length === 0) return null;

  const health = await (opts.probeHealth ?? probeDesktopHealth)(endpoint);
  if (!health) return null;
  // Do not attach to a Desktop host reporting error status or failed resident workers.
  if (health.status === 'error' || (health.unhealthyModels !== undefined && health.unhealthyModels.length > 0)) {
    return null;
  }

  const chatNames = new Set(chatModels.map((m) => m.name));

  let modelId: string | undefined;
  if (explicitModel !== undefined) {
    if (!chatNames.has(explicitModel)) return null;
    modelId = explicitModel;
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
    if (!loaded) return null;
    resident = true;
  }

  return {
    serveUrl: `${endpoint.url}/v1`,
    serveToken: endpoint.token,
    modelId,
    resident,
  };
}
