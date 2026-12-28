import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { chmod, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer as createNetServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { supportsAutomaticDFlash2, type LoadableModel, type LoadModelOptions } from '@mlx-node/lm';
import { launchPresetFor } from '@mlx-node/lm/family-data';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { discoverMlxModels } from '../../../packages/agent/src/models.js';
import { handleCodingAgentModels } from '../../../packages/dashboard/src/api/handlers/models.js';
import { sidecarHostOptions } from '../../../packages/desktop/src/inference/sidecar.js';
import { isServingStatus } from '../../../packages/desktop/src/main/supervisor/state.js';
import {
  createInferenceHost,
  InferenceHostClosedError,
  InsecureBindError,
  LAUNCHER_ENGINE_POLICY,
  AGENT_HOST_THINKING,
  ModelNotFoundError,
  NoModelsDiscoveredError,
  nativeContextEstimate,
  type InferenceHost,
  type InferenceHostOptions,
} from '../../../packages/server/src/host/index.js';

/**
 * `createInferenceHost` is the piece three front-ends share — `mlx serve`,
 * `mlx launch claude`, and the desktop app's Electron `utilityProcess` — so
 * the invariants that matter here are the ones a supervisor cannot see and
 * cannot fix: temp roots reclaimed on every exit path, engine env written
 * exactly when asked and never otherwise, and out-of-band loads taking the
 * same allocator brackets the HTTP path takes.
 *
 * No native weights are ever materialized: `loadModel` is injected. The paged
 * override machinery IS real, because the thing being pinned is precisely
 * whether its temp clones survive.
 */

const CHUNK_ENV = 'MLX_PAGED_PREFILL_CHUNK_SIZE';
const PERSIST_ENV = 'MLX_PERSIST_PAGED_CACHE';
const originalPersistEnv = process.env[PERSIST_ENV];
const BLOCKS_ENV = 'MLX_COLD_CAPTURE_BLOCKS_PER_TURN';
const BUDGET_ENV = 'MLX_COLD_CAPTURE_BUDGET_MS';
const originalBlocksEnv = process.env[BLOCKS_ENV];
const originalBudgetEnv = process.env[BUDGET_ENV];

let hosts: InferenceHost[] = [];
let scratchDirs: string[] = [];
const originalChunkEnv = process.env[CHUNK_ENV];
const originalAnthropicModel = process.env.ANTHROPIC_MODEL;

afterEach(async () => {
  const openHosts = hosts;
  hosts = [];
  for (const host of openHosts) await host.close({ timeoutMs: 250 }).catch(() => undefined);

  const dirs = scratchDirs;
  scratchDirs = [];
  for (const dir of dirs) await rm(dir, { recursive: true, force: true }).catch(() => undefined);

  if (originalChunkEnv === undefined) delete process.env[CHUNK_ENV];
  else process.env[CHUNK_ENV] = originalChunkEnv;
  if (originalPersistEnv === undefined) delete process.env[PERSIST_ENV];
  else process.env[PERSIST_ENV] = originalPersistEnv;
  if (originalBlocksEnv === undefined) delete process.env[BLOCKS_ENV];
  else process.env[BLOCKS_ENV] = originalBlocksEnv;
  if (originalBudgetEnv === undefined) delete process.env[BUDGET_ENV];
  else process.env[BUDGET_ENV] = originalBudgetEnv;
  if (originalAnthropicModel === undefined) delete process.env.ANTHROPIC_MODEL;
  else process.env.ANTHROPIC_MODEL = originalAnthropicModel;
});

/** A models dir whose entries `discoverModels` accepts without reading weights. */
async function makeModelsDir(names: string[]): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), 'mlx-host-models-'));
  scratchDirs.push(root);
  for (const name of names) {
    const dir = join(root, name);
    await mkdir(dir, { recursive: true });
    await writeFile(join(dir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }), 'utf-8');
    await writeFile(join(dir, 'model.safetensors'), 'not-real-weights', 'utf-8');
  }
  return root;
}

/** Stand-in for a materialized native model. Nothing here is ever invoked. */
function fakeModel(): LoadableModel {
  return {} as unknown as LoadableModel;
}

/** Metadata-only checkpoint: discovery is real, while the injected loader replaces weights. */
function ggufHeader(architecture: string): Buffer {
  const string = (text: string): Buffer => {
    const bytes = Buffer.from(text);
    const length = Buffer.alloc(8);
    length.writeBigUInt64LE(BigInt(bytes.length));
    return Buffer.concat([length, bytes]);
  };
  const header = Buffer.alloc(24);
  header.write('GGUF');
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(1n, 16);
  const stringType = Buffer.alloc(4);
  stringType.writeUInt32LE(8);
  return Buffer.concat([header, string('general.architecture'), stringType, string(architecture)]);
}

/** Manually-controlled promise for lifecycle tests; resolving twice is harmless. */
function deferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

async function start(opts: InferenceHostOptions): Promise<InferenceHost> {
  const host = await createInferenceHost({
    port: 0,
    disableStore: true,
    // The startup sweep touches the real OS temp dir; the one test that wants
    // it opts back in explicitly.
    sweepOrphanTempRoots: false,
    loadModel: async () => fakeModel(),
    estimateContextWindow: async () => null,
    ...opts,
  });
  hosts.push(host);
  return host;
}

/** A port nothing is listening on, released before it is handed back. */
async function pickFreePort(): Promise<number> {
  const probe = createNetServer();
  const port = await new Promise<number>((resolve, reject) => {
    probe.on('error', reject);
    probe.listen(0, '127.0.0.1', () => {
      const address = probe.address();
      resolve(address !== null && typeof address === 'object' ? address.port : 0);
    });
  });
  await new Promise<void>((resolve) => probe.close(() => resolve()));
  return port;
}

/** Resolves if `port` can be bound; rejects EADDRINUSE if something holds it. */
async function bindThenRelease(port: number): Promise<void> {
  const probe = createNetServer();
  await new Promise<void>((resolve, reject) => {
    probe.on('error', reject);
    probe.listen(port, '127.0.0.1', () => resolve());
  });
  await new Promise<void>((resolve) => probe.close(() => resolve()));
}

/** Temp roots this process' host machinery owns, by the pid-scoped name. */
async function ownTempRoots(): Promise<string[]> {
  const prefix = `mlx-inference-host-${process.pid}-`;
  return (await readdir(tmpdir())).filter((name) => name.startsWith(prefix)).sort();
}

/** Roots that appeared since `before` — isolates a test from its neighbours. */
async function newTempRoots(before: string[]): Promise<string[]> {
  const now = await ownTempRoots();
  return now.filter((name) => !before.includes(name));
}

describe('createInferenceHost — discovery and model binding', () => {
  it.each(
    ['qwen35', 'gemma4', 'muse-glimmer'].flatMap((family) =>
      ['top-level', 'nested'].map((layout) => ({ family, layout })),
    ),
  )('serves the same $layout $family GGUF IDs used by agent setup', async ({ family, layout }) => {
    const modelsDir = await makeModelsDir([]);
    const repo = layout === 'top-level' ? modelsDir : join(modelsDir, 'downloaded-repo');
    await mkdir(repo, { recursive: true });
    if (family !== 'qwen35' || layout === 'nested') {
      await writeFile(
        join(repo, 'config.json'),
        JSON.stringify({ model_type: family === 'qwen35' ? 'qwen3_5' : family.replace('-', '_') }),
      );
      await writeFile(join(repo, 'tokenizer.json'), '{}');
    }
    const names = [`${family}-Q4_K_XL`, `${family}-Q6_K_XL`];
    for (const name of [...names, `${family}-mmproj-Q4_K_XL`, `${family}-draft-Q4_K_XL`]) {
      await writeFile(join(repo, `${name}.gguf`), ggufHeader(family));
    }
    const agentModels = await discoverMlxModels(modelsDir);
    expect(agentModels.map(({ discovered }) => discovered.name)).toEqual(names);
    expect(
      await handleCodingAgentModels({
        modelsDir,
        tracesDir: '',
        runtimeDir: '',
        cacheRoot: '',
        prefixCacheRoot: undefined,
      }),
    ).toEqual({
      models: names.map((name) => ({ name })),
    });

    const loadedPaths: string[] = [];
    const host = await start({
      modelsDir,
      model: names[1],
      // Muse's paged override converts real tensors before the loader seam.
      // Keep this fixture focused on inventory and ID-to-file routing.
      pagedModelTypes: [],
      loadModel: async (path) => {
        loadedPaths.push(path);
        return fakeModel();
      },
    });
    expect(host.boundModel).toBe(names[1]);
    const response = await fetch(`${host.url}/v1/models`);
    expect(response.status).toBe(200);
    const body = (await response.json()) as { data: { id: string }[] };
    expect(body.data.map(({ id }) => id).sort()).toEqual(names);
    for (const name of names) await host.loadModel(name);
    expect(loadedPaths).toEqual(names.map((name) => join(repo, `${name}.gguf`)));
    expect(host.health().models.resident).toEqual([names[1]]);
  });

  it('preserves a converted Qwen directory ID when a source XL GGUF remains beside the weights', async () => {
    const modelsDir = await makeModelsDir([]);
    const name = 'qwen3.8-mxfp4-mlx';
    const repo = join(modelsDir, name);
    await mkdir(repo);
    await writeFile(join(repo, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
    await writeFile(join(repo, 'model.safetensors'), 'converted weights');
    await writeFile(join(repo, 'source-Q4_K_XL.gguf'), ggufHeader('qwen35'));
    const loadedPaths: string[] = [];
    const host = await start({
      modelsDir,
      model: name,
      pagedModelTypes: [],
      loadModel: async (path) => {
        loadedPaths.push(path);
        return fakeModel();
      },
    });
    expect(host.boundModel).toBe(name);
    expect(await (await fetch(`${host.url}/v1/models`)).json()).toMatchObject({ data: [{ id: name }] });
    await host.loadModel(name);
    expect(loadedPaths).toEqual([repo]);
  });

  it('binds the alphabetically-first model by default', async () => {
    const modelsDir = await makeModelsDir(['zeta', 'alpha', 'mid']);
    delete process.env.ANTHROPIC_MODEL;
    const host = await start({ modelsDir });
    expect(host.models.map((m) => m.name)).toEqual(['alpha', 'mid', 'zeta']);
    expect(host.boundModel).toBe('alpha');
    expect(host.modelsDir).toBe(modelsDir);
  });

  it('prefers ANTHROPIC_MODEL over the alphabetical default', async () => {
    const modelsDir = await makeModelsDir(['alpha', 'zeta']);
    process.env.ANTHROPIC_MODEL = 'zeta';
    const host = await start({ modelsDir });
    expect(host.boundModel).toBe('zeta');
  });

  it('prefers the explicit option over ANTHROPIC_MODEL', async () => {
    const modelsDir = await makeModelsDir(['alpha', 'zeta']);
    process.env.ANTHROPIC_MODEL = 'zeta';
    const host = await start({ modelsDir, model: 'alpha' });
    expect(host.boundModel).toBe('alpha');
  });

  it('forwards an explicit unbounded queue policy to the embedded server', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, maxQueueDepthPerModel: 'unbounded' });
    host.server.registry.register('queue-policy-probe', fakeModel() as never);

    expect(host.server.registry.getSessionRegistry('queue-policy-probe')?.queueDepthLimit).toBeUndefined();
  });

  it('throws NoModelsDiscoveredError for an empty models dir', async () => {
    const modelsDir = await mkdtemp(join(tmpdir(), 'mlx-host-empty-'));
    scratchDirs.push(modelsDir);
    await expect(start({ modelsDir })).rejects.toBeInstanceOf(NoModelsDiscoveredError);
  });

  it.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
    'propagates an unreadable entry instead of claiming no models',
    async () => {
      // A scan that could not evaluate its only entry is INCOMPLETE, not
      // empty: the I/O error propagates so the desktop supervisor's bounded
      // crash retries apply, instead of the permanent NoModelsDiscoveredError
      // exit. config.json is made unreadable; the file is restored by the
      // scratch-dir cleanup.
      const modelsDir = await makeModelsDir(['alpha']);
      const config = join(modelsDir, 'alpha', 'config.json');
      await chmod(config, 0o000);
      const error = await start({ modelsDir }).catch((e: unknown) => e);
      expect(error).toBeInstanceOf(Error);
      expect(error).not.toBeInstanceOf(NoModelsDiscoveredError);
      await chmod(config, 0o600);
    },
  );

  it('throws ModelNotFoundError rather than silently falling back', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    // Silently binding `alpha` here would look like success and then serve the
    // wrong model for the whole session.
    const err = await start({ modelsDir, model: 'nope' }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ModelNotFoundError);
    expect((err as ModelNotFoundError).available).toEqual(['alpha']);
  });

  it('rejects a bogus ANTHROPIC_MODEL too, not just a bogus option', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    process.env.ANTHROPIC_MODEL = 'ghost';
    await expect(start({ modelsDir })).rejects.toBeInstanceOf(ModelNotFoundError);
  });
});

describe('createInferenceHost — binding and health', () => {
  it('reports the port the kernel actually assigned for port 0', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, port: 0 });
    expect(host.port).toBeGreaterThan(0);
    expect(host.url).toBe(`http://127.0.0.1:${host.port}`);
  });

  it('answers GET /health on the advertised URL', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir });
    const res = await fetch(`${host.url}/health`);
    expect(res.status).toBe(200);
    const body = (await res.json()) as { status: string; pid: number };
    expect(body.status).toBe('ok');
    expect(body.pid).toBe(process.pid);
    expect(host.health().status).toBe('ok');
  });

  it('binds a bracketed IPv6 loopback without passing URL syntax to listen()', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, host: '[::1]', port: 0 });

    // Preserve the caller-facing spelling while binding the equivalent bare
    // literal. Before normalization createServer forwarded `[::1]` to Node,
    // which treated it as a hostname and rejected startup with ENOTFOUND.
    expect(host.host).toBe('[::1]');
    const address = host.server.server.address();
    expect(address !== null && typeof address === 'object' ? address.address : null).toBe('::1');
    expect(host.url).toBe(`http://[::1]:${host.port}`);
    expect((await fetch(`${host.url}/health`)).status).toBe(200);
  });

  it('stops answering once closed', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir });
    const url = `${host.url}/health`;
    expect((await fetch(url)).status).toBe(200);
    await host.close({ timeoutMs: 0 });
    await expect(fetch(url)).rejects.toThrow();
  });

  /**
   * The socket is bound and the controller is wired several statements before
   * `attachLogger` runs, and `attachLogger` opens with a synchronous `mkdirSync`
   * that throws on an unwritable `--log-dir`. Without rollback the rejection
   * strands a fully working inference endpoint that no one holds a handle to:
   * `createInferenceHost` never returned, so the only `close()` is unreachable.
   *
   * An explicit port is the whole point — with `port: 0` the kernel picks one,
   * nothing reports it back on the failure path, and the leak is unobservable.
   */
  it('releases the bound port when attachLogger throws', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const port = await pickFreePort();

    await expect(
      createInferenceHost({
        modelsDir,
        port,
        disableStore: true,
        sweepOrphanTempRoots: false,
        loadModel: async () => fakeModel(),
        logDir: join(tmpdir(), 'mlx-host-logdir-never-created'),
        attachLogger: () => {
          throw new Error('mkdirSync failed: EACCES');
        },
      }),
      // The ORIGINAL failure, not a secondary error from the rollback itself.
    ).rejects.toThrow('mkdirSync failed: EACCES');

    // The real assertion: the port is genuinely free again. Re-binding it would
    // fail EADDRINUSE if the rollback had not closed the server.
    await expect(bindThenRelease(port)).resolves.toBeUndefined();
  });
});

/**
 * Nothing is resident at boot — `createInferenceHost` only DISCOVERS. The first
 * request that names a model is what loads it, which is the contract `mlx serve`
 * documents ("lazily loads a model on the first request that names one") and the
 * only reason the host can return before a 27 GB materialization.
 *
 * That hook reached the Anthropic endpoints and not the OpenAI one, so the very
 * first `/v1/responses` 404'd against a `/v1/models` list that advertised the
 * model — and for a client id that only exists as an alias, it 404'd forever.
 */
describe('createInferenceHost — lazy load on the first request', () => {
  /** Counts loads and answers with a stand-in; no weights are ever read. */
  function countingHost(): {
    loads: string[];
    start: (over?: Partial<InferenceHostOptions>) => Promise<InferenceHost>;
  } {
    const loads: string[] = [];
    return {
      loads,
      start: async (over = {}) => {
        const modelsDir = await makeModelsDir(['alpha', 'beta']);
        return start({
          modelsDir,
          model: 'beta',
          loadModel: async (path: string) => {
            loads.push(path);
            return fakeModel();
          },
          ...over,
        });
      },
    };
  }

  /**
   * A fake model has no `resetCaches`, so a resolved request dies later in
   * dispatch with a 500. That is the point: 404 means the name was never
   * resolved, anything else means the lazy hook ran. Asserting "not 404" alone
   * would be too weak, so the load count and the registry are checked too.
   */
  async function post(host: InferenceHost, path: string, model: string): Promise<{ status: number; body: string }> {
    const res = await fetch(`${host.url}${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model, input: 'hi', messages: [{ role: 'user', content: 'hi' }], max_tokens: 1 }),
    });
    return { status: res.status, body: await res.text() };
  }

  it('resolves the bound model for a first-ever POST /v1/responses', async () => {
    const { loads, start: startHost } = countingHost();
    const host = await startHost();
    expect(host.server.registry.list()).toHaveLength(0);

    const res = await post(host, '/v1/responses', 'beta');

    expect(res.status).not.toBe(404);
    expect(res.body).not.toContain('not_found_error');
    expect(loads).toHaveLength(1);
    expect(host.server.registry.get('beta')).toBeDefined();
  });

  // The half a "preload the bound model at boot" fix would not cover.
  it('resolves a discovered model that is not the bound one', async () => {
    const { loads, start: startHost } = countingHost();
    const host = await startHost();

    const res = await post(host, '/v1/responses', 'alpha');

    expect(res.status).not.toBe(404);
    expect(loads).toHaveLength(1);
    expect(host.server.registry.get('alpha')).toBeDefined();
  });

  // An OpenAI/Codex client names an id that exists nowhere on disk. The resolver
  // aliases it onto the resident model; without it this 404s forever, not just
  // on the first request.
  it('aliases an unknown client model id, as the Anthropic path does', async () => {
    const { start: startHost } = countingHost();
    const host = await startHost();

    const viaResponses = await post(host, '/v1/responses', 'gpt-5-codex');
    expect(viaResponses.status).not.toBe(404);
    expect(host.server.registry.get('gpt-5-codex')).toBeDefined();
  });

  // Mutation M12: `releaseAll` skips `dispose` → red (dispose stays 0).
  it('POST /v1/memory/release frees the weights and the next request loads them again', async () => {
    const disposed: string[] = [];
    const { loads, start: startHost } = countingHost();
    const host = await startHost({
      loadModel: async (path: string) => {
        loads.push(path);
        return { dispose: async () => void disposed.push(path) } as unknown as LoadableModel;
      },
    });
    expect((await post(host, '/v1/messages', 'beta')).status).not.toBe(404);
    expect(loads).toHaveLength(1);

    const release = await fetch(`${host.url}/v1/memory/release`, { method: 'POST' });
    expect(release.status).toBe(200);
    expect(await release.json()).toMatchObject({ released: true, weights: { released: true, restores: 0 } });
    expect(disposed).toEqual(loads);
    expect(host.server.registry.list()).toHaveLength(0);
    expect(host.health()).toMatchObject({ status: 'ok', weights: { idleReleaseSeconds: 600, released: true } });

    expect((await post(host, '/v1/messages', 'beta')).status).not.toBe(404);
    expect(loads).toHaveLength(2);
    expect(host.health().weights).toMatchObject({ released: false, restores: 1 });
  });

  it('Standby loads its model on wake, and the switch works while the host runs', async () => {
    const { loads, start: startHost } = countingHost();
    const keepAlive: number[] = [];
    const lines: string[] = [];
    const host = await startHost({
      standby: true,
      standbyModel: async (models) => models.find((model) => model.name === 'alpha')?.name ?? null,
      setResidencyKeepAlive: (seconds) => void keepAlive.push(seconds),
      loadModel: async (path: string) => {
        loads.push(path);
        return { dispose: async () => {} } as unknown as LoadableModel;
      },
      log: (line) => lines.push(line),
    });
    const send = (path: string, body?: unknown): Promise<Response> =>
      fetch(`${host.url}${path}`, {
        method: 'POST',
        ...(body === undefined ? {} : { headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }),
      });
    const settled = async (count: number): Promise<void> => {
      await vi.waitFor(() => {
        expect(loads).toHaveLength(count);
        expect(host.health().status).toBe('ok');
      });
    };
    expect([loads, host.health().weights?.idleReleaseSeconds]).toEqual([[], null]);
    host.wake(true);
    await settled(1);
    expect(host.server.registry.get('alpha')).toBeDefined();

    // Unload wins over Standby until somebody asks for a model again, or turns it on again.
    expect((await send('/v1/models/unload')).status).toBe(200);
    expect(host.server.registry.list()).toHaveLength(0);
    expect((await send('/v1/memory/standby', { on: 'yes' })).status).toBe(400);
    expect(await (await send('/v1/memory/standby', { on: false })).json()).toEqual({ on: false });
    expect(host.health().weights?.idleReleaseSeconds).toBe(600);
    expect(loads).toHaveLength(1);
    expect(await (await send('/v1/memory/standby', { on: true })).json()).toEqual({ on: true });
    await settled(2);
    expect(host.server.registry.get('alpha')).toBeDefined();
    expect(keepAlive).toEqual([600, Infinity, 600, Infinity]);
    expect(lines.filter((line) => line.includes('Standby'))).toEqual([]);
  });

  // The control: the Anthropic path already behaved. If this ever regresses the
  // comparison above stops meaning anything.
  it('still resolves for POST /v1/messages', async () => {
    const { loads, start: startHost } = countingHost();
    const host = await startHost();

    const res = await post(host, '/v1/messages', 'beta');

    expect(res.status).not.toBe(404);
    expect(loads).toHaveLength(1);
  });
});

describe('createInferenceHost — the agent hosts thinking options', () => {
  /** A model that records the config of every native dispatch and answers with an empty stop. */
  function recordingModel(configs: Array<Record<string, unknown>>): LoadableModel {
    const result = {
      text: 'ok',
      toolCalls: [],
      thinkingEnabled: true,
      numTokens: 1,
      promptTokens: 1,
      reasoningTokens: 0,
      finishReason: 'stop',
      rawText: 'ok',
      cachedTokens: 0,
    };
    async function* stream(): AsyncGenerator<Record<string, unknown>> {
      yield { ...result, done: true, thinking: null };
    }
    const record = (config: unknown): void => {
      configs.push({ ...(config as Record<string, unknown>) });
    };
    return {
      chatSessionStart: async (_messages: unknown, config: unknown) => (record(config), result),
      chatSessionContinue: async (_messages: unknown, config: unknown) => (record(config), result),
      chatSessionContinueTool: async (_messages: unknown, config: unknown) => (record(config), result),
      chatStreamSessionStart: (_messages: unknown, config: unknown) => (record(config), stream()),
      chatStreamSessionContinue: (_messages: unknown, config: unknown) => (record(config), stream()),
      chatStreamSessionContinueTool: (_messages: unknown, config: unknown) => (record(config), stream()),
      resetCaches: async () => undefined,
    } as unknown as LoadableModel;
  }

  async function served(over: Partial<InferenceHostOptions>, path: string, body: Record<string, unknown>) {
    const configs: Array<Record<string, unknown>> = [];
    const host = await start({
      modelsDir: await makeModelsDir(['alpha']),
      model: 'alpha',
      loadModel: async () => recordingModel(configs),
      ...over,
    });
    const res = await fetch(`${host.url}${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'alpha', ...body }),
    });
    await res.text();
    expect(res.status).toBe(200);
    const config = configs[0] ?? {};
    return {
      budget: config.thinkingTokenBudget,
      guard: config.thinkingCycleGuard,
      endText: config.thinkingEndText,
    };
  }

  const messages = { messages: [{ role: 'user', content: 'hi' }], max_tokens: 8 };
  const desktop = (): Partial<InferenceHostOptions> => {
    const options = sidecarHostOptions({});
    return {
      thinkingTokenBudget: options.thinkingTokenBudget,
      thinkingCycleGuard: options.thinkingCycleGuard,
      thinkingEndText: options.thinkingEndText,
    };
  };

  // Mutation: drop `thinkingCycleGuard` from the host's server config → red.
  it("the desktop engine's three values reach a Messages request; Responses gets none of them", async () => {
    expect(await served(desktop(), '/v1/messages', messages)).toEqual({
      budget: AGENT_HOST_THINKING.tokenBudget,
      guard: true,
      endText: AGENT_HOST_THINKING.endText,
    });
    expect(await served(desktop(), '/v1/responses', { input: 'hi', max_output_tokens: 8 })).toEqual({
      budget: undefined,
      guard: undefined,
      endText: undefined,
    });
  });

  // `mlx serve` by hand: "default: no cap".
  it('a host started with none of them sends none', async () => {
    expect(await served({}, '/v1/messages', messages)).toEqual({
      budget: undefined,
      guard: undefined,
      endText: undefined,
    });
  });
});

describe('createInferenceHost — the family output cap', () => {
  async function request(host: InferenceHost, model: string): Promise<void> {
    const res = await fetch(`${host.url}/v1/messages/count_tokens`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model, messages: [{ role: 'user', content: '.' }] }),
    });
    await res.text();
  }

  function capOf(host: InferenceHost, name: string): number | undefined {
    const sessions = host.server.registry.getSessionRegistry(name);
    expect(sessions, name).toBeDefined();
    return sessions!.outputTokenLimit;
  }

  /** The cap after each way `swap.ts` binds a name; every one of them writes it again. */
  async function caps(over: Partial<InferenceHostOptions>): Promise<Record<string, number | undefined>> {
    const models = { modelsDir: await makeModelsDir(['alpha', 'beta', 'broken']), model: 'alpha' };
    const first = await start({ ...models, ...over });
    await request(first, 'first-name');
    const host = await start({
      ...models,
      loadModel: async (path: string) => {
        if (path.endsWith('broken')) throw new Error('cannot load');
        return fakeModel();
      },
      ...over,
    });
    await host.loadModel('alpha');
    const load = capOf(host, 'alpha');
    await request(host, 'late-name');
    const lateAlias = capOf(host, 'late-name');
    await host.loadModel('beta');
    const swap = capOf(host, 'beta');
    // Only a model that a request still uses comes back after a failed load.
    host.server.registry.acquireDispatchLease('beta');
    await expect(host.loadModel('broken')).rejects.toThrow('cannot load');
    return { load, lateAlias, swap, failedSwap: capOf(host, 'beta'), firstAlias: capOf(first, 'first-name') };
  }

  // Mutation: one registration of `swap.ts` takes the cap from the preset itself → that step has it back.
  it('is the preset with the option absent, and none after a load, an alias, a swap and a failed swap with it', async () => {
    const preset = launchPresetFor('qwen3_5')!.maxOutputTokens;
    expect(preset).toBeGreaterThan(0);
    const each = (cap: number | undefined) => ({
      load: cap,
      lateAlias: cap,
      swap: cap,
      failedSwap: cap,
      firstAlias: cap,
    });
    expect(await caps({})).toEqual(each(preset));
    const { uncappedOutput } = sidecarHostOptions({});
    expect(await caps({ uncappedOutput })).toStrictEqual(each(undefined));
  });
});

describe('createInferenceHost — a dropped chat model is released', () => {
  const TOKEN = 'per-launch-secret';

  async function select(host: InferenceHost, model: string): Promise<void> {
    const res = await fetch(`${host.url}/v1/messages/count_tokens`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': TOKEN },
      body: JSON.stringify({ model, messages: [{ role: 'user', content: '.' }] }),
    });
    await res.text();
  }

  it('collects once per swap and per unload, never for a request with no drop; the next request loads again', async () => {
    const loads: string[] = [];
    let collections = 0;
    const host = await start({
      modelsDir: await makeModelsDir(['alpha', 'beta']),
      authToken: TOKEN,
      loadModel: async (path: string) => {
        loads.push(path);
        return fakeModel();
      },
      collectGarbage: () => {
        collections += 1;
      },
    });

    await select(host, 'beta');
    await select(host, 'mlx-local');
    await select(host, 'beta');
    expect(host.health().models.resident).toEqual(['beta', 'mlx-local']);
    await select(host, 'alpha');
    await vi.waitFor(() => expect(collections).toBe(1));
    expect(host.health().models.resident).toEqual(['alpha', 'mlx-local']);
    await select(host, 'alpha');
    await select(host, 'mlx-local');

    expect((await fetch(`${host.url}/v1/models/unload`, { method: 'POST' })).status).toBe(401);
    expect(
      (await fetch(`${host.url}/v1/models/unload`, { method: 'GET', headers: { 'x-api-key': TOKEN } })).status,
    ).toBe(405);
    const res = await fetch(`${host.url}/v1/models/unload`, { method: 'POST', headers: { 'x-api-key': TOKEN } });
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ unloaded: ['alpha'] });
    expect(host.health().models.resident).toEqual([]);
    await vi.waitFor(() => expect(collections).toBe(2));

    await select(host, 'mlx-local');
    expect(loads).toHaveLength(3);
    expect(host.health().models.resident).toEqual(['alpha', 'mlx-local']);
  });

  // Mutation: `unloadModels` calls `disposeAll` → red (dispose never runs).
  it('the unload answers after the model is disposed', async () => {
    const loads: string[] = [];
    const disposed: string[] = [];
    const host = await start({
      modelsDir: await makeModelsDir(['alpha']),
      authToken: TOKEN,
      loadModel: async (path: string) => {
        loads.push(path);
        return { dispose: async () => void disposed.push(path) } as unknown as LoadableModel;
      },
      collectGarbage: () => undefined,
    });
    await select(host, 'alpha');
    expect(loads).toHaveLength(1);
    const res = await fetch(`${host.url}/v1/models/unload`, { method: 'POST', headers: { 'x-api-key': TOKEN } });
    expect(await res.json()).toEqual({ unloaded: ['alpha'] });
    expect(disposed).toEqual(loads);
    expect(host.health().models.resident).toEqual([]);
  });

  it('a host with no collector still unloads', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const host = await start({ modelsDir: await makeModelsDir(['alpha']), authToken: TOKEN, collectGarbage: null });
      await select(host, 'alpha');
      const res = await fetch(`${host.url}/v1/models/unload`, { method: 'POST', headers: { 'x-api-key': TOKEN } });
      expect(await res.json()).toEqual({ unloaded: ['alpha'] });
      await vi.waitFor(() => expect(warn).toHaveBeenCalledTimes(1));
    } finally {
      warn.mockRestore();
    }
  });
});

describe('createInferenceHost — a network-reachable bind must be gated', () => {
  /**
   * Every route but the `/health` carve-out runs inference, so an
   * unauthenticated bind on a routable interface hands the GPU, the RAM and
   * the on-disk model list to anyone who can route to this machine. There is
   * no serving posture that makes that acceptable, so it fails at startup.
   */

  const AUTH_ENV = 'MLX_SERVER_AUTH_TOKEN';

  afterEach(() => {
    delete process.env[AUTH_ENV];
  });

  it('refuses a wildcard bind with no token, and listens on nothing', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    for (const host of ['0.0.0.0', '::']) {
      await expect(start({ modelsDir, host, port: 0 }), host).rejects.toBeInstanceOf(InsecureBindError);
    }
    // `hostUrl` advertises a wildcard bind as loopback, so the refusal has to
    // come from the BIND address; a check on the advertised URL would pass.
    await expect(start({ modelsDir, host: '192.168.7.7', port: 0 })).rejects.toBeInstanceOf(InsecureBindError);
  });

  it('names the fix in the message — this is the only signal the operator gets', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    await expect(start({ modelsDir, host: '0.0.0.0' })).rejects.toThrow(/auth token|MLX_SERVER_AUTH_TOKEN/);
  });

  it('refuses BEFORE mutating anything outside the call', async () => {
    // The engine policy writes `process.env`, and the temp sweep and discovery
    // both touch the filesystem. A guard placed after them leaves the refused
    // start's side effects behind — and `MLX_PAGED_PREFILL_CHUNK_SIZE` latches
    // in the native layer through a `OnceLock`, so it cannot be taken back.
    delete process.env[CHUNK_ENV];
    await expect(
      start({ modelsDir: '/definitely/not/a/models/dir', host: '0.0.0.0', enginePolicy: LAUNCHER_ENGINE_POLICY }),
    ).rejects.toBeInstanceOf(InsecureBindError);
    expect(process.env[CHUNK_ENV]).toBeUndefined();
  });

  it('allows a non-loopback bind once a token is configured', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, host: '0.0.0.0', port: 0, authToken: 'a-real-secret' });
    expect(host.port).toBeGreaterThan(0);
    expect((await fetch(`${host.url}/v1/models`, { headers: { 'x-api-key': 'a-real-secret' } })).status).toBe(200);
    expect((await fetch(`${host.url}/v1/models`)).status).toBe(401);
  });

  it('accepts the token from MLX_SERVER_AUTH_TOKEN, which the handler also honours', async () => {
    // Refusing here would be the guard disagreeing with the gate it is
    // guarding: `createServer` picks the env var up, so the server WOULD be
    // protected. Two copies of the "is there a token" rule is how that drifts.
    process.env[AUTH_ENV] = 'from-the-environment';
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, host: '0.0.0.0', port: 0 });
    expect((await fetch(`${host.url}/v1/models`)).status).toBe(401);
  });

  it('ignores an EMPTY MLX_SERVER_AUTH_TOKEN, which enables nothing', async () => {
    // `MLX_SERVER_AUTH_TOKEN=` in a launcher script does not configure auth —
    // treating it as a token here would open the bind it is meant to gate.
    process.env[AUTH_ENV] = '';
    const modelsDir = await makeModelsDir(['alpha']);
    await expect(start({ modelsDir, host: '0.0.0.0' })).rejects.toBeInstanceOf(InsecureBindError);
  });

  it('refuses an EMPTY explicit token instead of treating it as one', async () => {
    // `mlx serve --host 0.0.0.0 --auth-token "$TOKEN"` with `TOKEN` unset
    // arrived here as `''`. The guard read that as "auth is configured" and
    // allowed the wildcard bind; the comparator then accepted an empty
    // `x-api-key`, because `timingSafeEqual` on two empty buffers is true. The
    // result was inference published to the LAN under a guessable credential.
    const modelsDir = await makeModelsDir(['alpha']);
    await expect(start({ modelsDir, host: '0.0.0.0', port: 0, authToken: '' })).rejects.toThrow(/empty string/);
  });

  it('refuses an empty explicit token on loopback too', async () => {
    // Downgrading to "no auth" here would silently hand back the
    // unauthenticated, wildcard-CORS server the operator was trying not to
    // start — fail-open in the other direction.
    const modelsDir = await makeModelsDir(['alpha']);
    await expect(start({ modelsDir, host: '127.0.0.1', port: 0, authToken: '' })).rejects.toThrow(/empty string/);
  });

  it('leaves an unauthenticated loopback bind exactly as it was', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    for (const bind of ['127.0.0.1', 'localhost', undefined]) {
      const host = await start({ modelsDir, host: bind, port: 0 });
      expect((await fetch(`${host.url}/v1/models`)).status, String(bind)).toBe(200);
    }
  });
});

describe('createInferenceHost — a tokenized host still answers the supervisor', () => {
  /**
   * The desktop sidecar now binds with a per-launch token. The supervisor
   * polls `/health` with NO credential and reads `response.ok` plus
   * `body.status`; if either changed, a healthy sidecar would never reach
   * `running` and the restart budget would crash-loop it. Asserted against the
   * supervisor's own predicate rather than a restated list of statuses.
   */

  it('serves an anonymous /health that the supervisor reads as serving', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, authToken: 'per-launch-secret' });

    const res = await fetch(`${host.url}/health`);
    expect(res.ok).toBe(true);
    const body = (await res.json()) as { status: string };
    expect(isServingStatus(body.status)).toBe(true);
  });

  it('withholds the model names an anonymous poll must not see', async () => {
    const modelsDir = await makeModelsDir(['a-client-project-name']);
    const host = await start({ modelsDir, authToken: 'per-launch-secret' });
    await host.loadModel('a-client-project-name');

    expect(await (await fetch(`${host.url}/health`)).text()).not.toContain('a-client-project-name');
    const authed = await (await fetch(`${host.url}/health`, { headers: { 'x-api-key': 'per-launch-secret' } })).json();
    expect((authed as { models: { resident: string[] } }).models.resident).toContain('a-client-project-name');
  });

  it('gates the generative endpoints the supervisor never touches', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, authToken: 'per-launch-secret' });

    const anonymous = await fetch(`${host.url}/v1/messages`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'alpha', messages: [{ role: 'user', content: 'hi' }], max_tokens: 8 }),
    });
    expect(anonymous.status).toBe(401);
    expect((await fetch(`${host.url}/v1/models`, { headers: { 'x-api-key': 'wrong-secret' } })).status).toBe(401);
    // …and no wildcard for a browser to spend a leaked token through.
    expect(anonymous.headers.get('access-control-allow-origin')).toBeNull();
  });
});

describe('createInferenceHost — out-of-band loadModel', () => {
  it.each([
    ['qwen3_5', 'qwen3.8-27b-mxfp4-mlx', 'qwen3.8-27b-dflash2'],
    ['qwen3_5_moe', 'qwen3.6-35b-a3b-q4-k-mlx', 'qwen3.6-35b-a3b-dflash2'],
  ])('finds a new %s draft and loads the source directory', async (family, name, draftName) => {
    const modelsDir = await makeModelsDir([name]);
    await writeFile(join(modelsDir, name, 'config.json'), JSON.stringify({ model_type: family }));
    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });
    const draft = join(modelsDir, draftName);
    await mkdir(draft);
    await writeFile(join(draft, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    await writeFile(join(draft, 'model.safetensors'), 'weights');
    await host.loadModel(name);
    expect(calls).toHaveLength(1);
    expect(calls[0].options).toEqual(
      supportsAutomaticDFlash2(family as 'qwen3_5' | 'qwen3_5_moe') ? { draftModelPath: draft } : undefined,
    );
    expect(calls[0].options?.autoDraftModelPath).toBeUndefined();
    expect(calls[0].path).toBe(join(modelsDir, name));
    expect(host.health().models.resident).toEqual([name]);
  });

  it('routes an external inkling2 DFlash2 companion through autoDraftModelPath and leaves native layouts unset', async () => {
    const modelsDir = await makeModelsDir([]);
    const externalDraft = join(modelsDir, 'inkling-2-mini-dflash2');
    await mkdir(externalDraft);
    await writeFile(
      join(externalDraft, 'config.json'),
      JSON.stringify({ architectures: ['DFlash2DraftModel'], hidden_size: 2304, num_target_layers: 48 }),
    );
    await writeFile(join(externalDraft, 'model.safetensors'), 'dflash2-weights');

    // 1. Direct sibling directory under modelsDir: native load discovers sibling inkling-2-mini-dflash2 directly.
    const siblingDir = join(modelsDir, 'inkling-2-mini');
    await mkdir(siblingDir);
    await writeFile(join(siblingDir, 'config.json'), JSON.stringify({ model_type: 'inkling2_loop' }));
    await writeFile(join(siblingDir, 'model.safetensors'), 'weights');

    // 2. Variant-folder GGUF (mlx download layout): modelsDir is outside dirname(modelDir), so host forwards via autoDraftModelPath.
    const variantDir = join(modelsDir, 'inkling-2-mini-gguf', 'UD-Q4_K_M');
    await mkdir(variantDir, { recursive: true });
    const variantGguf = join(variantDir, 'Inkling-2-Mini-UD-Q4_K_M.gguf');
    await writeFile(variantGguf, ggufHeader('inkling2'));

    // 3. Variant-folder GGUF with a colocated draft/: native load discovers draft/ directly, so host leaves both unset.
    const colocatedDir = join(modelsDir, 'inkling-2-mini-gguf', 'UD-Q6_K_M');
    await mkdir(colocatedDir, { recursive: true });
    const colocatedGguf = join(colocatedDir, 'Inkling-2-Mini-UD-Q6_K_M.gguf');
    await writeFile(colocatedGguf, ggufHeader('inkling2'));
    const colocatedDraft = join(colocatedDir, 'draft');
    await mkdir(colocatedDraft);
    await writeFile(
      join(colocatedDraft, 'config.json'),
      JSON.stringify({ architectures: ['DFlash2DraftModel'], hidden_size: 2304, num_target_layers: 48 }),
    );
    await writeFile(join(colocatedDraft, 'model.safetensors'), 'colocated-weights');

    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });

    const autoEnabled = supportsAutomaticDFlash2('inkling2');
    await host.loadModel('Inkling-2-Mini-UD-Q4_K_M');
    await host.loadModel('inkling-2-mini');
    await host.loadModel('Inkling-2-Mini-UD-Q6_K_M');

    expect(calls).toEqual([
      {
        path: variantGguf,
        options: autoEnabled ? { autoDraftModelPath: externalDraft } : { autoLoadDraft: false },
      },
      {
        path: siblingDir,
        options: autoEnabled ? undefined : { autoLoadDraft: false },
      },
      {
        path: colocatedGguf,
        options: autoEnabled ? undefined : { autoLoadDraft: false },
      },
    ]);
    for (const call of calls) {
      expect(call.options?.draftModelPath).toBeUndefined();
    }
  });

  it('routes an external hy_v4_flash DFly2-B6 companion through autoDraftModelPath and leaves native layouts unset', async () => {
    const modelsDir = await makeModelsDir([]);
    const externalDraft = join(modelsDir, 'hy4-flash-dfly2-b6');
    await mkdir(externalDraft);
    await writeFile(
      join(externalDraft, 'config.json'),
      JSON.stringify({ model_type: 'hy4_angelspec_draft', architectures: ['HY4DFlyDraftModel'], block_size: 6 }),
    );
    await writeFile(join(externalDraft, 'model.safetensors'), 'dfly2-weights');

    // 1. Direct repo GGUF under modelsDir/hy4-flash-gguf: native load discovers sibling hy4-flash-dfly2-b6 directly.
    const directDir = join(modelsDir, 'hy4-flash-gguf');
    await mkdir(directDir);
    const directGguf = join(directDir, 'Hy4-flash-Q4_K_M-00001-of-00002.gguf');
    await writeFile(directGguf, ggufHeader('hy_v4_flash'));
    await writeFile(join(directDir, 'Hy4-flash-Q4_K_M-00002-of-00002.gguf'), 'shard');

    // 2. Variant-folder GGUF: modelsDir is outside dirname(modelDir), so host forwards via autoDraftModelPath.
    const variantDir = join(modelsDir, 'hy4-flash-variants', 'Q4_K_M');
    await mkdir(variantDir, { recursive: true });
    const variantGguf = join(variantDir, 'Hy4-flash-Variant-Q4_K_M-00001-of-00002.gguf');
    await writeFile(variantGguf, ggufHeader('hy_v4_flash'));
    await writeFile(join(variantDir, 'Hy4-flash-Variant-Q4_K_M-00002-of-00002.gguf'), 'shard');

    // 3. Variant-folder GGUF with a colocated draft/ (even corrupt/invalid weights):
    //    host MUST still forward the external shared companion via autoDraftModelPath so
    //    native Rust tries colocated draft/ first and can soft-fall back to modelsDir.
    const colocatedDir = join(modelsDir, 'hy4-flash-variants', 'Q3_K');
    await mkdir(colocatedDir, { recursive: true });
    const colocatedGguf = join(colocatedDir, 'Hy4-flash-Q3_K-00001-of-00002.gguf');
    await writeFile(colocatedGguf, ggufHeader('hy_v4_flash'));
    await writeFile(join(colocatedDir, 'Hy4-flash-Q3_K-00002-of-00002.gguf'), 'shard');
    const colocatedDraft = join(colocatedDir, 'draft');
    await mkdir(colocatedDraft);
    await writeFile(
      join(colocatedDraft, 'config.json'),
      JSON.stringify({ model_type: 'hy4_angelspec_draft', architectures: ['HY4DFlyDraftModel'], block_size: 6 }),
    );
    await writeFile(join(colocatedDraft, 'model.safetensors'), 'corrupt-colocated-weights');

    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });

    const autoEnabled = supportsAutomaticDFlash2('hy_v4_flash');
    await host.loadModel('Hy4-flash-Variant-Q4_K_M');
    await host.loadModel('Hy4-flash-Q4_K_M');
    await host.loadModel('Hy4-flash-Q3_K');

    expect(calls).toEqual([
      {
        path: variantGguf,
        options: autoEnabled ? { autoDraftModelPath: externalDraft } : { autoLoadDraft: false },
      },
      {
        path: directGguf,
        options: autoEnabled ? undefined : { autoLoadDraft: false },
      },
      {
        path: colocatedGguf,
        options: autoEnabled ? { autoDraftModelPath: externalDraft } : { autoLoadDraft: false },
      },
    ]);
    for (const call of calls) {
      expect(call.options?.draftModelPath).toBeUndefined();
    }
  });

  it('forwards the source hy_v4_flash DFly2-B6 companion via autoDraftModelPath when pagedConfigOverrides clones the directory', async () => {
    const modelsDir = await makeModelsDir([]);
    const modelDir = join(modelsDir, 'hy4-flash-dir');
    await mkdir(modelDir);
    await writeFile(join(modelDir, 'config.json'), JSON.stringify({ model_type: 'hy_v4_flash' }));
    await writeFile(join(modelDir, 'model.safetensors'), 'weights');
    const siblingDraft = join(modelsDir, 'hy4-flash-dfly2-b6');
    await mkdir(siblingDraft);
    await writeFile(
      join(siblingDraft, 'config.json'),
      JSON.stringify({ model_type: 'hy4_angelspec_draft', architectures: ['HY4DFlyDraftModel'], block_size: 6 }),
    );
    await writeFile(join(siblingDraft, 'model.safetensors'), 'dfly2-weights');

    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      pagedModelTypes: ['hy_v4_flash'],
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });

    await host.loadModel('hy4-flash-dir');
    expect(calls).toHaveLength(1);
    expect(calls[0].path).not.toBe(modelDir);
    expect(calls[0].options).toEqual(
      supportsAutomaticDFlash2('hy_v4_flash') ? { autoDraftModelPath: siblingDraft } : { autoLoadDraft: false },
    );
    expect(calls[0].options?.draftModelPath).toBeUndefined();
  });

  it.each([
    ['qwen3_5', 'qwen3.8-27b-mxfp4-mlx'],
    ['qwen3_5_moe', 'qwen3.6-35b-a3b-q4-k-mlx'],
  ])('loads a %s directory without a draft from the source, with no overlay', async (family, name) => {
    const modelsDir = await makeModelsDir([name]);
    await writeFile(join(modelsDir, name, 'config.json'), JSON.stringify({ model_type: family }));
    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });
    await host.loadModel(name);
    expect(calls).toHaveLength(1);
    expect(calls[0].options).toBeUndefined();
    expect(calls[0].path).toBe(join(modelsDir, name));
  });

  /** A store with a 27B and a Flash Next target, each with its released draft beside it. */
  async function storeWithBothDrafts(): Promise<{ modelsDir: string; draft27b: string }> {
    const modelsDir = await makeModelsDir(['qwen3.8-27b-mxfp4-mlx', 'qwen3.8-flash-next']);
    await writeFile(join(modelsDir, 'qwen3.8-flash-next', 'config.json'), JSON.stringify({ model_type: 'qwen4_exp' }));
    const draft27b = join(modelsDir, 'qwen3.8-27b-dflash2');
    await mkdir(draft27b);
    await writeFile(join(draft27b, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    await writeFile(join(draft27b, 'model.safetensors'), 'weights');
    const flashDraft = join(modelsDir, 'qwen3.8-flash-next-dflash2');
    await mkdir(flashDraft);
    await writeFile(
      join(flashDraft, 'config.json'),
      JSON.stringify({
        architectures: ['DFlash2DraftModel'],
        hidden_size: 2560,
        num_target_layers: 48,
        dflash_config: { block_size: 8 },
      }),
    );
    await writeFile(join(flashDraft, 'model.safetensors'), 'weights');
    return { modelsDir, draft27b };
  }

  it('keeps sibling Flash Next auto-discovery soft (never strict draftModelPath); 27B keeps its draft', async () => {
    const { modelsDir, draft27b } = await storeWithBothDrafts();
    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });
    expect(host.models.map((model) => model.name).sort()).toEqual(['qwen3.8-27b-mxfp4-mlx', 'qwen3.8-flash-next']);
    await host.loadModel('qwen3.8-flash-next');
    await host.loadModel('qwen3.8-27b-mxfp4-mlx');
    const flashAutoEnabled = supportsAutomaticDFlash2('qwen4_exp');
    expect(calls[0], 'Flash Next: soft native discovery (no strict draftModelPath)').toEqual({
      path: join(modelsDir, 'qwen3.8-flash-next'),
      options: flashAutoEnabled ? undefined : { autoLoadDraft: false },
    });
    expect(calls[1], '27B: its draft').toEqual({
      path: join(modelsDir, 'qwen3.8-27b-mxfp4-mlx'),
      options: process.platform === 'darwin' ? { draftModelPath: draft27b } : undefined,
    });
  });

  it('estimates sibling Flash Next with soft native discovery (never strict draftModelPath); 27B keeps its draft', async () => {
    const { modelsDir, draft27b } = await storeWithBothDrafts();
    const asked = new Map<string, unknown>();
    let done: () => void = () => undefined;
    const both = new Promise<void>((resolve) => (done = resolve));
    await start({
      modelsDir,
      estimateContextWindow: async (_path, modelType, options) => {
        asked.set(String(modelType), options);
        if (asked.size === 2) done();
        return null;
      },
    });
    await both;
    const flashAutoEnabled = supportsAutomaticDFlash2('qwen4_exp');
    expect(asked.get('qwen4_exp'), 'Flash Next: soft native discovery').toEqual(
      flashAutoEnabled ? {} : { autoLoadDraft: false },
    );
    expect(asked.get('qwen3_5'), '27B: its draft').toEqual(
      process.platform === 'darwin' ? { draftModelPath: draft27b } : {},
    );
  });

  it('routes quant-subfolder qwen4_exp DFlash2 companion through autoDraftModelPath for load and estimate', async () => {
    const modelsDir = await makeModelsDir([]);
    const siblingDraft = join(modelsDir, 'qwen3.8-flash-next-dflash2');
    await mkdir(siblingDraft);
    await writeFile(
      join(siblingDraft, 'config.json'),
      JSON.stringify({
        architectures: ['DFlash2DraftModel'],
        hidden_size: 2560,
        num_target_layers: 48,
        dflash_config: { block_size: 8 },
      }),
    );
    await writeFile(join(siblingDraft, 'model.safetensors'), 'dflash2-weights');

    const quantDir = join(modelsDir, 'qwen3.8-flash-next-gguf', 'UD-Q4_K_XL');
    await mkdir(quantDir, { recursive: true });
    const shard1 = join(quantDir, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf');
    await writeFile(shard1, ggufHeader('qwen4exp'));
    await writeFile(join(quantDir, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf'), 'shard');
    await writeFile(join(quantDir, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf'), 'shard');
    await writeFile(join(quantDir, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf'), 'shard');

    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    let estOptions: unknown;
    let estDone: () => void = () => undefined;
    const estimated = new Promise<void>((resolve) => (estDone = resolve));
    const host = await start({
      modelsDir,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
      estimateContextWindow: async (_path, _modelType, options) => {
        estOptions = options;
        estDone();
        return null;
      },
    });
    await estimated;
    const autoEnabled = supportsAutomaticDFlash2('qwen4_exp');
    expect(estOptions).toEqual(autoEnabled ? { autoDraftModelPath: siblingDraft } : { autoLoadDraft: false });

    const modelName = host.models[0].name;
    await host.loadModel(modelName);
    expect(calls).toEqual([
      {
        path: shard1,
        options: autoEnabled ? { autoDraftModelPath: siblingDraft } : { autoLoadDraft: false },
      },
    ]);
    expect(calls[0].options?.draftModelPath).toBeUndefined();
  });

  // Mutation: drop the `kvFormat` pass-through → red (qwen3_5 load gets no kvFormat).
  // Mutation: drop the family check → red (gemma4 load gets kvFormat).
  it('kvFormat reaches the qwen loader only', async () => {
    const modelsDir = await makeModelsDir(['qwen', 'gemma']);
    await writeFile(join(modelsDir, 'gemma', 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      kvFormat: 'bf16',
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });
    expect(host.models.map((model) => model.name).sort()).toEqual(['gemma', 'qwen']);
    await host.loadModel('qwen');
    await host.loadModel('gemma');
    expect(calls.map((call) => call.options)).toEqual([{ kvFormat: 'bf16' }, undefined]);
  });

  // Mutation: drop the `acceptsMaxMemory` check in the host → red (gemma4
  // load gets maxMemoryBytes). Mutation: drop the pass-through → red.
  // Mutation: drop `acceptsMaxMemory` from the qwen4_exp family → red (the
  // Flash Next load gets no budget).
  it('maxMemoryBytes reaches the qwen and Flash Next loaders only', async () => {
    const modelsDir = await makeModelsDir(['qwen', 'gemma', 'flash']);
    await writeFile(join(modelsDir, 'gemma', 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    await writeFile(join(modelsDir, 'flash', 'config.json'), JSON.stringify({ model_type: 'qwen4_exp' }));
    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      maxMemoryBytes: 30_064_771_072,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });
    await host.loadModel('qwen');
    await host.loadModel('gemma');
    await host.loadModel('flash');
    expect(calls.map((call) => call.options)).toEqual([
      { maxMemoryBytes: 30_064_771_072 },
      undefined,
      { maxMemoryBytes: 30_064_771_072 },
    ]);
  });

  // Mutation: drop the `acceptsMaxContext` check in the host → red (gemma4
  // load gets maxContextTokens). Mutation: drop `acceptsMaxContext` from the
  // qwen4_exp family → red (the Flash Next load gets no count).
  it('maxContextTokens reaches the qwen and Flash Next loaders only', async () => {
    const modelsDir = await makeModelsDir(['qwen', 'gemma', 'flash']);
    await writeFile(join(modelsDir, 'gemma', 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    await writeFile(join(modelsDir, 'flash', 'config.json'), JSON.stringify({ model_type: 'qwen4_exp' }));
    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      maxContextTokens: 102_400,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });
    await host.loadModel('qwen');
    await host.loadModel('gemma');
    await host.loadModel('flash');
    expect(calls.map((call) => call.options)).toEqual([
      { maxContextTokens: 102_400 },
      undefined,
      { maxContextTokens: 102_400 },
    ]);
  });

  // Mutation: drop `acceptsMaxMemory` or `acceptsCacheDisk` from the
  // hy_v4_flash row → red (the Hy4 load gets no budget or no SSD cache size).
  it('maxMemoryBytes and cacheDisk reach the Hy4-flash loader', async () => {
    const modelsDir = await makeModelsDir(['hy4', 'gemma']);
    await writeFile(join(modelsDir, 'hy4', 'config.json'), JSON.stringify({ model_type: 'hy_v4_flash' }));
    await writeFile(join(modelsDir, 'gemma', 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await start({
      modelsDir,
      maxMemoryBytes: 103_079_215_104,
      cacheDisk: '0',
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return fakeModel();
      },
    });
    await host.loadModel('hy4');
    await host.loadModel('gemma');
    expect(calls.map((call) => call.options)).toEqual([{ maxMemoryBytes: 103_079_215_104, cacheDisk: '0' }, undefined]);
  });

  // Mutation: drop the hy_v4_flash branch in `nativeContextEstimate` → red
  // (the Qwen3.5 estimator is asked to price a Hy4 entry).
  it('asks no estimator for a Hy4-flash entry', async () => {
    const asked: string[] = [];
    const estimate = nativeContextEstimate(
      async (_path, modelType) => {
        asked.push(modelType);
        return { windowTokens: 48_601, bound: 'memory' };
      },
      async () => {
        asked.push('qwen4_exp');
        return { windowTokens: 65_536, bound: 'memory' };
      },
    );
    expect(await estimate('/hy4', 'hy_v4_flash', { maxMemoryBytes: 1_024, maxContextTokens: 131_072 })).toBeNull();
    expect(await estimate('/nemochonk', 'nemochonk', { maxMemoryBytes: 1_024, maxContextTokens: 262_144 })).toBeNull();
    expect(asked).toEqual([]);
  });

  // Mutation: drop `maxContextTokens` from the qwen4_exp estimator options in
  // `nativeContextEstimate` → red. Mutation: drop `kvFormat` from them → red.
  // Mutation: drop `draftModelPath` from them → red (the draft goes unpriced).
  // Mutation: drop `cacheDisk` from them → red (a load with the SSD cache off
  // plans no staging, the estimate would).
  it('hands maxContextTokens to both estimators', async () => {
    const asked: Array<{ family: string; options?: unknown }> = [];
    const estimate = nativeContextEstimate(
      async (_path, modelType, options) => {
        asked.push({ family: modelType, options });
        return { windowTokens: 102_400, bound: 'memory' };
      },
      async (_path, options) => {
        asked.push({ family: 'flash-next', options });
        return { windowTokens: 102_400, bound: 'memory' };
      },
    );
    await estimate('/flash', 'qwen4_exp', { maxContextTokens: 102_400 });
    await estimate('/flash', 'qwen4_exp', { kvFormat: 'int8' });
    await estimate('/flash', 'qwen4_exp', { cacheDisk: '0' });
    await estimate('/flash', 'qwen4_exp', { draftModelPath: '/flash-draft' });
    await estimate('/qwen', 'qwen3_5', { maxContextTokens: 409_600 });
    expect(asked).toEqual([
      { family: 'flash-next', options: { maxContextTokens: 102_400 } },
      { family: 'flash-next', options: { kvFormat: 'int8' } },
      { family: 'flash-next', options: { cacheDisk: '0' } },
      { family: 'flash-next', options: { draftModelPath: '/flash-draft' } },
      { family: 'qwen3_5', options: { maxContextTokens: 409_600 } },
    ]);
  });

  // Mutation: drop the `--max-context` seed in `startContextEstimates` → red
  // (262144 before the estimate lands). Mutation: keep the seed when the
  // estimate fails → red (the trained window is not restored).
  it('lists the --max-context count before the estimate lands', async () => {
    const modelsDir = await makeModelsDir(['qwen', 'gemma']);
    await writeFile(join(modelsDir, 'gemma', 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    const asked: unknown[] = [];
    let fail: (error: Error) => void = () => undefined;
    const pending = new Promise<never>((_resolve, reject) => (fail = reject));
    let started: () => void = () => undefined;
    const estimating = new Promise<void>((resolve) => (started = resolve));
    const host = await start({
      modelsDir,
      maxContextTokens: 102_400,
      estimateContextWindow: async (_path, _modelType, options) => {
        asked.push(options);
        started();
        return pending;
      },
    });
    const windows = async (): Promise<Record<string, number>> => {
      const body = (await (await fetch(`${host.url}/v1/models`)).json()) as {
        data: Array<{ id: string; context_window: number }>;
      };
      return Object.fromEntries(body.data.map((entry) => [entry.id, entry.context_window]));
    };
    await estimating;
    expect(asked).toEqual([{ maxContextTokens: 102_400 }]);
    const before = await windows();
    expect(before.qwen).toBe(102_400);
    expect(before.gemma).not.toBe(102_400);
    fail(new Error("Qwen3.5: --max-context 102400 exceeds the 48601 tokens the model and this Mac's memory allow"));
    await pending.catch(() => undefined);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect((await windows()).qwen).toBe(262_144);
  });

  // Mutation: price qwen4_exp with the qwen3_5 estimator in
  // `nativeContextEstimate` → red. The draft goes with it: the estimator
  // prices its weights and lane.
  it('prices a Flash Next entry with its own estimator', async () => {
    const asked: Array<{ family: string; path: string; options?: unknown }> = [];
    const estimate = nativeContextEstimate(
      async (path, modelType, options) => {
        asked.push({ family: modelType, path, options });
        return { windowTokens: 48_601, bound: 'memory' };
      },
      async (path, options) => {
        asked.push({ family: 'flash-next', path, options });
        return { windowTokens: 65_536, bound: 'memory' };
      },
    );
    expect(
      await estimate('/flash', 'qwen4_exp', {
        kvFormat: 'int8',
        maxMemoryBytes: 25_769_803_776,
        draftModelPath: '/draft',
      }),
    ).toEqual({ windowTokens: 65_536, bound: 'memory' });
    expect(await estimate('/qwen', 'qwen3_5', { maxMemoryBytes: 1_024 })).toEqual({
      windowTokens: 48_601,
      bound: 'memory',
    });
    expect(asked).toEqual([
      {
        family: 'flash-next',
        path: '/flash',
        options: { kvFormat: 'int8', maxMemoryBytes: 25_769_803_776, draftModelPath: '/draft' },
      },
      { family: 'qwen3_5', path: '/qwen', options: { maxMemoryBytes: 1_024 } },
    ]);
  });

  // Mutation: fall back to `entry.contextWindow` in `listModels` (ignore the
  // estimate) → red (262144 before load). Mutation: estimate every family →
  // red (gemma's estimate is asked for).
  it('lists the load-free estimate before load and the served window after', async () => {
    const modelsDir = await makeModelsDir(['qwen', 'gemma']);
    await writeFile(join(modelsDir, 'gemma', 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    const asked: Array<{ path: string; modelType: string; options?: unknown }> = [];
    const loaded: string[] = [];
    let settle: () => void = () => undefined;
    const estimated = new Promise<void>((resolve) => (settle = resolve));
    const host = await start({
      modelsDir,
      kvFormat: 'int8',
      maxMemoryBytes: 25_769_803_776,
      estimateContextWindow: async (path, modelType, options) => {
        asked.push({ path, modelType, options });
        settle();
        return { windowTokens: 48_601, bound: 'memory' };
      },
      loadModel: async (path) => {
        loaded.push(path);
        return {
          contextLimits: () => ({ trainedWindowTokens: 262_144, effectiveWindowTokens: 40_000 }),
        } as unknown as LoadableModel;
      },
    });
    await estimated;
    expect(asked).toEqual([
      {
        path: expect.any(String),
        modelType: 'qwen3_5',
        options: { kvFormat: 'int8', maxMemoryBytes: 25_769_803_776 },
      },
    ]);
    const windows = async (): Promise<Record<string, number>> => {
      const body = (await (await fetch(`${host.url}/v1/models`)).json()) as {
        data: Array<{ id: string; context_window: number }>;
      };
      return Object.fromEntries(body.data.map((entry) => [entry.id, entry.context_window]));
    };
    const before = await windows();
    expect(before.qwen).toBe(48_601);
    expect(before.gemma).not.toBe(48_601);
    await host.loadModel('qwen');
    expect(loaded).toEqual([asked[0]?.path]);
    expect((await windows()).qwen).toBe(40_000);
  });

  // Mutation: estimate on `entry.path` instead of the resolved path → red (the
  // estimate reads use_block_paged_cache false and differs from the load path).
  it('estimates the paged overlay the load reads', async () => {
    const modelsDir = await makeModelsDir(['qwen']);
    await writeFile(
      join(modelsDir, 'qwen', 'config.json'),
      JSON.stringify({ model_type: 'qwen3_5', use_block_paged_cache: false }),
    );
    const asked: string[] = [];
    const estimatedConfigs: Array<Record<string, unknown>> = [];
    const loaded: string[] = [];
    const estimated = deferred();
    const host = await start({
      modelsDir,
      pagedModelTypes: ['qwen3_5'],
      estimateContextWindow: async (path) => {
        asked.push(path);
        estimatedConfigs.push(
          JSON.parse(await readFile(join(path, 'config.json'), 'utf-8')) as Record<string, unknown>,
        );
        estimated.resolve();
        return null;
      },
      loadModel: async (path) => {
        loaded.push(path);
        return fakeModel();
      },
    });
    await estimated.promise;
    expect(estimatedConfigs[0]?.use_block_paged_cache).toBe(true);
    await host.loadModel('qwen');
    expect(asked).toEqual(loaded);
  });

  // Mutation: estimate on a forced overlay clone → red (an unmanaged family
  // passes through, so the estimate reads the source directory).
  it('estimates the source directory when the family has no overlay', async () => {
    const modelsDir = await makeModelsDir(['qwen']);
    const asked: string[] = [];
    const estimated = deferred();
    await start({
      modelsDir,
      pagedModelTypes: [],
      estimateContextWindow: async (path) => {
        asked.push(path);
        estimated.resolve();
        return null;
      },
    });
    await estimated.promise;
    expect(asked).toEqual([join(modelsDir, 'qwen')]);
  });

  it('makes the model resident and records the load on /health', async () => {
    const modelsDir = await makeModelsDir(['alpha', 'beta']);
    const host = await start({ modelsDir });

    expect(host.health().models.resident).toEqual([]);
    expect(host.health().lastLoad).toBeNull();

    await host.loadModel('beta');

    expect(host.health().models.resident).toContain('beta');
    // `lastLoad` is written only by `ModelWorkCoordinator.withModelLoad`.
    // Asserting it is how we pin that the out-of-band path really took the
    // writer bracket instead of calling the swap controller bare — a bare
    // call would race the process-wide Metal allocator against live
    // inference and leave this null.
    expect(host.health().lastLoad).toMatchObject({ label: 'beta', ok: true, error: null });
  });

  it('swaps rather than accumulating residents', async () => {
    const modelsDir = await makeModelsDir(['alpha', 'beta']);
    const host = await start({ modelsDir });

    await host.loadModel('alpha');
    await host.loadModel('beta');

    // Routing through `ServerInstance.loadModel` (which only ever registers)
    // would leave BOTH here and, in production, both sets of weights in RAM.
    expect(host.health().models.resident).toEqual(['beta']);
  });

  it('rejects an unknown name instead of aliasing it onto the resident', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir });
    await expect(host.loadModel('ghost')).rejects.toBeInstanceOf(ModelNotFoundError);
    // The swap controller WOULD alias an unknown name (that is right for
    // Claude Code's hardcoded `claude-haiku-*`); a supervisor asking for a
    // specific model must get an error, not a silent substitution.
    expect(host.health().models.resident).toEqual([]);
  });

  it('surfaces a load failure and records it on /health', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({
      modelsDir,
      loadModel: async () => {
        throw new Error('weights are gibberish');
      },
    });

    await expect(host.loadModel('alpha')).rejects.toThrow('weights are gibberish');
    expect(host.health().lastLoad).toMatchObject({ label: 'alpha', ok: false });
    expect(host.health().status).toBe('error');
  });
});

describe('createInferenceHost — engine policy', () => {
  it('writes nothing to the environment when no policy is requested', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    delete process.env[CHUNK_ENV];
    await start({ modelsDir });
    expect(process.env[CHUNK_ENV]).toBeUndefined();
  });

  it('applies the launcher policy when one is requested', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    delete process.env[CHUNK_ENV];
    await start({ modelsDir, enginePolicy: LAUNCHER_ENGINE_POLICY });
    expect(process.env[CHUNK_ENV]).toBe('2048');
  });

  it('never overrides a value the operator already set', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    process.env[CHUNK_ENV] = '4096';
    await start({ modelsDir, enginePolicy: LAUNCHER_ENGINE_POLICY });
    expect(process.env[CHUNK_ENV]).toBe('4096');
  });
});

describe('createInferenceHost — paged KV disk cache', () => {
  /** Load `alpha` through the real host and return the disk-cache env the native load reads at that moment. */
  async function persistEnvAtLoad(opts: InferenceHostOptions): Promise<{ env: string | undefined; host: boolean }> {
    const modelsDir = await makeModelsDir(['alpha']);
    const seen: (string | undefined)[] = [];
    const host = await start({
      modelsDir,
      ...opts,
      port: 0,
      host: '127.0.0.1',
      loadModel: async () => {
        seen.push(process.env[PERSIST_ENV]);
        return fakeModel();
      },
    });
    await host.loadModel('alpha');
    expect(seen).toHaveLength(1);
    return { env: seen[0], host: host.persistPagedCache };
  }

  it('the desktop engine loads every model with the disk cache on', async () => {
    delete process.env[PERSIST_ENV];
    expect(await persistEnvAtLoad(sidecarHostOptions({}))).toEqual({ env: '1', host: true });
  });

  it('MLX_PERSIST_PAGED_CACHE turns a default-on engine off, and an explicit flag beats it', async () => {
    process.env[PERSIST_ENV] = 'off';
    expect(await persistEnvAtLoad(sidecarHostOptions({}))).toEqual({ env: '0', host: false });
    process.env[PERSIST_ENV] = '0';
    expect(await persistEnvAtLoad({ persistPagedCache: { flag: true, byDefault: false } })).toEqual({
      env: '1',
      host: true,
    });
  });

  /** Load `alpha` through the real host and return the capture limits the native load reads at that moment. */
  async function captureEnvAtLoad(
    opts: InferenceHostOptions,
  ): Promise<{ blocks: string | undefined; ms: string | undefined; host: InferenceHost['coldCapture'] }> {
    const modelsDir = await makeModelsDir(['alpha']);
    const seen: { blocks: string | undefined; ms: string | undefined }[] = [];
    const host = await start({
      modelsDir,
      ...opts,
      port: 0,
      host: '127.0.0.1',
      loadModel: async () => {
        seen.push({ blocks: process.env[BLOCKS_ENV], ms: process.env[BUDGET_ENV] });
        return fakeModel();
      },
    });
    await host.loadModel('alpha');
    expect(seen).toHaveLength(1);
    await host.close({ timeoutMs: 250 });
    delete process.env[BLOCKS_ENV];
    delete process.env[BUDGET_ENV];
    return { ...seen[0]!, host: host.coldCapture };
  }

  it('the desktop engine loads every model with the whole-prompt capture limits', async () => {
    delete process.env[PERSIST_ENV];
    delete process.env[BLOCKS_ENV];
    delete process.env[BUDGET_ENV];
    expect(await captureEnvAtLoad(sidecarHostOptions({}))).toEqual({
      blocks: '63125',
      ms: '10000',
      host: { blocksPerTurn: 63_125, budgetMs: 10_000 },
    });
  });

  it('a capture limit the user set wins, one variable at a time, and a value native cannot parse does not', async () => {
    delete process.env[PERSIST_ENV];
    process.env[BLOCKS_ENV] = ' 4096 ';
    expect(await captureEnvAtLoad(sidecarHostOptions({}))).toEqual({
      blocks: ' 4096 ',
      ms: '10000',
      host: { blocksPerTurn: 4096, budgetMs: 10_000 },
    });
    process.env[BUDGET_ENV] = '0';
    expect(await captureEnvAtLoad(sidecarHostOptions({}))).toEqual({
      blocks: '63125',
      ms: '0',
      host: { blocksPerTurn: 63_125, budgetMs: 0 },
    });
    process.env[BLOCKS_ENV] = '1e4';
    expect(await captureEnvAtLoad(sidecarHostOptions({}))).toEqual({
      blocks: '63125',
      ms: '10000',
      host: { blocksPerTurn: 63_125, budgetMs: 10_000 },
    });
  });

  it('writes no capture limit when the disk cache resolves off, or when the entry keeps the native defaults', async () => {
    delete process.env[BLOCKS_ENV];
    delete process.env[BUDGET_ENV];
    process.env[PERSIST_ENV] = '0';
    expect(await captureEnvAtLoad(sidecarHostOptions({}))).toEqual({ blocks: undefined, ms: undefined, host: null });
    expect(await captureEnvAtLoad({ persistPagedCache: { flag: true, byDefault: false } })).toEqual({
      blocks: undefined,
      ms: undefined,
      host: { blocksPerTurn: 128, budgetMs: 250 },
    });
    process.env[PERSIST_ENV] = '1';
    expect(await captureEnvAtLoad({})).toEqual({
      blocks: undefined,
      ms: undefined,
      host: { blocksPerTurn: 128, budgetMs: 250 },
    });
  });

  it('a host given no switch turns the disk cache on unless the env turns it off, and writes the env', async () => {
    delete process.env[PERSIST_ENV];
    expect(await persistEnvAtLoad({})).toEqual({ env: '1', host: true });
    process.env[PERSIST_ENV] = 'off';
    expect(await persistEnvAtLoad({})).toEqual({ env: '0', host: false });
  });
});

describe('createInferenceHost — paged-override temp roots', () => {
  // The host overlays only the families it is told to.
  const pagedModelTypes = ['qwen3_5'];
  it('waits for an active host load before reclaiming its paged config', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const before = await ownTempRoots();
    const entered = deferred();
    const release = deferred();
    let resolvedPath: string | null = null;

    const host = await start({
      modelsDir,
      pagedModelTypes,
      loadModel: async (path) => {
        resolvedPath = path;
        entered.resolve();
        await release.promise;
        throw new Error('late load failure');
      },
    });

    const loading = host.loadModel('alpha');
    await entered.promise;
    expect(resolvedPath).not.toBeNull();
    expect(existsSync(join(resolvedPath!, 'config.json'))).toBe(true);

    const closing = host.close({ timeoutMs: 0 });
    let closeSettled = false;
    void closing.then(() => {
      closeSettled = true;
    });

    try {
      // `close()` has already flipped its synchronous admission latch, but
      // must remain pending and preserve the clone while the admitted loader
      // is still reading it.
      await Promise.resolve();
      expect(closeSettled).toBe(false);
      expect(existsSync(join(resolvedPath!, 'config.json'))).toBe(true);
      await expect(host.loadModel('alpha')).rejects.toBeInstanceOf(InferenceHostClosedError);
    } finally {
      release.resolve();
    }

    await expect(loading).rejects.toThrow('late load failure');
    await expect(closing).resolves.toBeUndefined();
    expect(await newTempRoots(before)).toHaveLength(0);
    await expect(host.loadModel('alpha')).rejects.toBeInstanceOf(InferenceHostClosedError);
  });

  it('waits for an HTTP lazy load after forcing its request socket closed', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const before = await ownTempRoots();
    const entered = deferred();
    const release = deferred();
    let resolvedPath: string | null = null;

    const host = await start({
      modelsDir,
      pagedModelTypes,
      loadModel: async (path) => {
        resolvedPath = path;
        entered.resolve();
        await release.promise;
        throw new Error('late HTTP load failure');
      },
    });

    // Token counting reaches the same lazy resolver without needing a real
    // native chat session after the fake model is registered. Attach the
    // rejection handler immediately: forced close intentionally destroys this
    // socket before the endpoint can send headers.
    const request = fetch(`${host.url}/v1/messages/count_tokens`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model: 'alpha',
        messages: [{ role: 'user', content: 'hi' }],
      }),
    }).catch(() => null);

    await entered.promise;
    expect(resolvedPath).not.toBeNull();
    const closing = host.close({ timeoutMs: 0 });
    let closeSettled = false;
    void closing.then(() => {
      closeSettled = true;
    });

    try {
      // `server.close()` can now finish because its timeout destroys the
      // socket, but the discarded async handler is still parked in the native
      // loader. Host close and override cleanup must continue to wait for it.
      expect(await request).toBeNull();
      await Promise.resolve();
      expect(closeSettled).toBe(false);
      expect(existsSync(join(resolvedPath!, 'config.json'))).toBe(true);
    } finally {
      release.resolve();
    }

    await closing;
    expect(await newTempRoots(before)).toHaveLength(0);
  });

  it('drains every concurrent host load admitted before close()', async () => {
    const modelsDir = await makeModelsDir(['alpha', 'beta']);
    const firstEntered = deferred();
    const firstRelease = deferred();
    const secondEntered = deferred();
    const secondRelease = deferred();
    let loadCount = 0;

    const host = await start({
      modelsDir,
      pagedModelTypes,
      loadModel: async () => {
        const call = loadCount++;
        if (call === 0) {
          firstEntered.resolve();
          await firstRelease.promise;
        } else {
          secondEntered.resolve();
          await secondRelease.promise;
        }
        return fakeModel();
      },
    });

    // The coordinator admits both synchronously, then parks beta behind
    // alpha's writer. close() must retain both outer promises, not merely
    // inspect whichever native loader happens to be active at that instant.
    const first = host.loadModel('alpha');
    const second = host.loadModel('beta');
    await firstEntered.promise;
    const closing = host.close({ timeoutMs: 0 });
    let closeSettled = false;
    void closing.then(() => {
      closeSettled = true;
    });

    try {
      firstRelease.resolve();
      await first;
      // Let the writer hand-off continuation run. Beta was admitted before
      // close, so it must enter even though the shutdown latch is now closed.
      await secondEntered.promise;
      expect(closeSettled).toBe(false);
    } finally {
      firstRelease.resolve();
      secondRelease.resolve();
    }

    await second;
    await closing;
    expect(loadCount).toBe(2);
    expect(host.health().models.resident).toEqual(['beta']);
  });

  it('names its temp root after this pid and removes it on close()', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const before = await ownTempRoots();
    const host = await start({ modelsDir, pagedModelTypes });

    await host.loadModel('alpha');

    // Both halves matter. A root under the pid-scoped prefix is what makes a
    // killed host's leftovers reclaimable at all; without it the sweep can
    // never match anything.
    expect(await newTempRoots(before)).toHaveLength(1);

    await host.close({ timeoutMs: 0 });
    expect(await newTempRoots(before)).toHaveLength(0);
  });

  it('still reclaims the temp root after a FAILED load', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const before = await ownTempRoots();
    const host = await start({
      modelsDir,
      pagedModelTypes,
      loadModel: async () => {
        throw new Error('boom');
      },
    });

    await expect(host.loadModel('alpha')).rejects.toThrow('boom');
    // The clone is created BEFORE the loader runs, so a failed load leaves a
    // root on disk with no model to show for it — the exact case where a
    // "clean up only what we successfully loaded" shortcut leaks forever.
    expect(await newTempRoots(before)).toHaveLength(1);

    await host.close({ timeoutMs: 0 });
    expect(await newTempRoots(before)).toHaveLength(0);
  });

  it('still reclaims the temp root when the logger fails to flush', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const logDir = await mkdtemp(join(tmpdir(), 'mlx-host-log-'));
    scratchDirs.push(logDir);
    const before = await ownTempRoots();

    const host = await start({
      modelsDir,
      pagedModelTypes,
      logDir,
      attachLogger: () => ({
        logDir,
        close: async () => {
          throw new Error('disk full');
        },
      }),
    });

    await host.loadModel('alpha');
    expect(host.logDir).toBe(logDir);

    // An unguarded `await logger.close()` would reject here and strand both
    // the server socket and the temp root.
    await expect(host.close({ timeoutMs: 0 })).resolves.toBeUndefined();
    expect(await newTempRoots(before)).toHaveLength(0);
  });

  /*
   * The logger records a request from that request's own `finish` handler, so
   * ending the log streams while the server is still serving drops exactly the
   * completion lines a verbose shutdown exists to capture — and, because the
   * write lands after `end()`, can take the process down with an uncaught
   * `ERR_STREAM_WRITE_AFTER_END`.
   *
   * `srv.listening` is the observable: it is false only once `server.close()`
   * has run, so asserting on it at logger-close time pins the order rather
   * than the wording of any comment.
   */
  it('closes the HTTP server before ending the log streams', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const logDir = await mkdtemp(join(tmpdir(), 'mlx-host-log-'));
    scratchDirs.push(logDir);

    let listeningWhenLoggerClosed: boolean | null = null;
    const host = await start({
      modelsDir,
      pagedModelTypes,
      logDir,
      attachLogger: (srv) => ({
        logDir,
        close: async () => {
          listeningWhenLoggerClosed = srv.listening;
        },
      }),
    });

    await host.close({ timeoutMs: 0 });

    expect(listeningWhenLoggerClosed).toBe(false);
  });

  it('is idempotent — a second close() neither throws nor re-runs disposal', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const host = await start({ modelsDir, pagedModelTypes });
    await host.loadModel('alpha');
    await host.close({ timeoutMs: 0 });
    await expect(host.close({ timeoutMs: 0 })).resolves.toBeUndefined();
  });

  it('sweeps a dead host root on startup and spares a live one', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const deadPid = spawnSync(process.execPath, ['-e', '0'], { stdio: 'ignore' }).pid;
    if (typeof deadPid !== 'number') throw new Error('spawnSync did not report a pid');

    const orphan = join(tmpdir(), `mlx-inference-host-${deadPid}-orphan`);
    const ours = join(tmpdir(), `mlx-inference-host-${process.pid}-live`);
    await mkdir(orphan, { recursive: true });
    await mkdir(ours, { recursive: true });
    scratchDirs.push(orphan, ours);

    await start({ modelsDir, sweepOrphanTempRoots: true });

    expect(existsSync(orphan)).toBe(false);
    expect(existsSync(ours)).toBe(true);
  });

  it('does not sweep when the caller opts out', async () => {
    const modelsDir = await makeModelsDir(['alpha']);
    const deadPid = spawnSync(process.execPath, ['-e', '0'], { stdio: 'ignore' }).pid;
    if (typeof deadPid !== 'number') throw new Error('spawnSync did not report a pid');

    const orphan = join(tmpdir(), `mlx-inference-host-${deadPid}-orphan-optout`);
    await mkdir(orphan, { recursive: true });
    scratchDirs.push(orphan);

    await start({ modelsDir, sweepOrphanTempRoots: false });

    expect(existsSync(orphan)).toBe(true);
  });
});

describe('createInferenceHost — runtime sampler', () => {
  it('stops the sampler on close and removes the live file', async () => {
    const savedHome = process.env.HOME;
    const savedMetrics = process.env.MLX_AGENT_METRICS;
    const home = await mkdtemp(join(tmpdir(), 'mlx-host-home-'));
    scratchDirs.push(home);
    process.env.HOME = home;
    delete process.env.MLX_AGENT_METRICS;
    try {
      const host = await start({ modelsDir: await makeModelsDir(['alpha']), hostKind: 'serve' });
      await host.loadModel('alpha');
      const runtimeDir = join(home, '.mlx-node', 'metrics', 'runtime');
      const liveFile = join(runtimeDir, `live-${process.pid}.json`);
      for (let i = 0; i < 200 && !existsSync(liveFile); i++) await new Promise((r) => setTimeout(r, 10));
      expect(existsSync(liveFile)).toBe(true);

      await host.close({ timeoutMs: 250 });
      expect(existsSync(liveFile)).toBe(false);
      const series = (await readdir(runtimeDir)).filter((name) => name.endsWith('.jsonl'));
      expect(series).toHaveLength(1);
      const records = (await readFile(join(runtimeDir, series[0]!), 'utf8'))
        .split('\n')
        .filter((line) => line.length > 0)
        .map((line) => JSON.parse(line) as { k: string; host?: string; port?: number; model?: string; ok?: boolean });
      expect(records[0]).toMatchObject({ k: 'proc', host: 'serve', port: host.port });
      expect(records.find((r) => r.k === 'load')).toMatchObject({ model: 'alpha', ok: true });
      expect(records.at(-1)!.k).toBe('exit');
    } finally {
      if (savedHome === undefined) delete process.env.HOME;
      else process.env.HOME = savedHome;
      if (savedMetrics === undefined) delete process.env.MLX_AGENT_METRICS;
      else process.env.MLX_AGENT_METRICS = savedMetrics;
    }
  });

  it("a chat load's record carries the warm-up report the loaded model holds", async () => {
    const savedHome = process.env.HOME;
    const savedMetrics = process.env.MLX_AGENT_METRICS;
    const home = await mkdtemp(join(tmpdir(), 'mlx-host-home-'));
    scratchDirs.push(home);
    process.env.HOME = home;
    delete process.env.MLX_AGENT_METRICS;
    class WarmedModel {
      get warmup(): unknown {
        return { ms: 3_400, steps: 50, skipped: 1, reset: 0, pipelines: 212, compileMs: 74_900, peakBytes: 4096 };
      }
    }
    try {
      const host = await start({
        modelsDir: await makeModelsDir(['alpha']),
        hostKind: 'serve',
        loadModel: async () => new WarmedModel() as unknown as LoadableModel,
      });
      await host.loadModel('alpha');
      await host.close({ timeoutMs: 250 });
      const runtimeDir = join(home, '.mlx-node', 'metrics', 'runtime');
      const series = (await readdir(runtimeDir)).filter((name) => name.endsWith('.jsonl'));
      const records = (await readFile(join(runtimeDir, series[0]!), 'utf8'))
        .split('\n')
        .filter((line) => line.length > 0)
        .map((line) => JSON.parse(line) as { k: string });
      expect(records.find((r) => r.k === 'load')).toMatchObject({
        model: 'alpha',
        ok: true,
        warmupMs: 3_400,
        warmupSteps: 50,
        warmupSkipped: 1,
        warmupReset: 0,
        warmupPipelines: 212,
        warmupCompileMs: 74_900,
        warmupPeakBytes: 4096,
      });
    } finally {
      if (savedHome === undefined) delete process.env.HOME;
      else process.env.HOME = savedHome;
      if (savedMetrics === undefined) delete process.env.MLX_AGENT_METRICS;
      else process.env.MLX_AGENT_METRICS = savedMetrics;
    }
  });

  it('the live file reports the disk cache switch the host resolved', async () => {
    const savedHome = process.env.HOME;
    const savedMetrics = process.env.MLX_AGENT_METRICS;
    const home = await mkdtemp(join(tmpdir(), 'mlx-host-home-'));
    scratchDirs.push(home);
    process.env.HOME = home;
    delete process.env.MLX_AGENT_METRICS;
    const liveFile = join(home, '.mlx-node', 'metrics', 'runtime', `live-${process.pid}.json`);
    const liveSwitch = async (env: string | undefined): Promise<unknown> => {
      if (env === undefined) delete process.env[PERSIST_ENV];
      else process.env[PERSIST_ENV] = env;
      const host = await start({ modelsDir: await makeModelsDir(['alpha']), ...sidecarHostOptions({}) });
      for (let i = 0; i < 200 && !existsSync(liveFile); i++) await new Promise((r) => setTimeout(r, 10));
      const live = JSON.parse(await readFile(liveFile, 'utf8')) as { persistPagedCache?: unknown };
      await host.close({ timeoutMs: 250 });
      return live.persistPagedCache;
    };
    try {
      expect(await liveSwitch('0')).toBe(false);
      expect(await liveSwitch(undefined)).toBe(true);
    } finally {
      if (savedHome === undefined) delete process.env.HOME;
      else process.env.HOME = savedHome;
      if (savedMetrics === undefined) delete process.env.MLX_AGENT_METRICS;
      else process.env.MLX_AGENT_METRICS = savedMetrics;
    }
  });
});

/**
 * The agent's title request names `mlx-local`, an alias of the loaded model.
 * Its first use after a load must not take the writer slot: that waits for
 * every running turn (and holds back every new one) though nothing loads.
 */
describe('createInferenceHost — an alias of the loaded model', () => {
  interface Turn {
    load: number;
    text: string;
  }

  /** Two-lane paged stand-ins; a turn whose text is `long` runs until `finishLong`. */
  function lanes(): {
    loads: string[];
    turns: Turn[];
    entered: (text: string) => Promise<void>;
    finishLong: () => void;
    loadModel: (path: string) => Promise<LoadableModel>;
  } {
    const loads: string[] = [];
    const turns: Turn[] = [];
    const waiters = new Map<string, () => void>();
    const longGate = deferred();
    const result = {
      text: 'ok',
      toolCalls: [],
      thinkingEnabled: false,
      numTokens: 1,
      promptTokens: 1,
      reasoningTokens: 0,
      finishReason: 'stop',
      rawText: 'ok',
      cachedTokens: 0,
    };
    const run = async (load: number, messages: Array<{ content?: unknown }>): Promise<void> => {
      const text = messages.map((m) => (typeof m.content === 'string' ? m.content : '')).join(' ');
      turns.push({ load, text });
      for (const [key, wake] of waiters) if (text.includes(key)) wake();
      if (text.includes('long')) await longGate.promise;
    };
    const loadModel = async (path: string): Promise<LoadableModel> => {
      loads.push(path);
      const load = loads.length - 1;
      async function* stream(): AsyncGenerator<Record<string, unknown>> {
        yield { ...result, done: true, thinking: null };
      }
      const start = async (messages: Array<{ content?: unknown }>) => (await run(load, messages), result);
      return {
        hasBlockPagedCache: () => true,
        maxConcurrentSequences: () => 4,
        chatSessionStart: start,
        chatSessionContinue: start,
        chatSessionContinueTool: start,
        chatStreamSessionStart: async function* (messages: Array<{ content?: unknown }>) {
          await run(load, messages);
          yield* stream();
        },
        resetCaches: async () => undefined,
      } as unknown as LoadableModel;
    };
    return {
      loads,
      turns,
      entered: (text) =>
        new Promise<void>((resolve) => {
          if (turns.some((turn) => turn.text.includes(text))) resolve();
          else waiters.set(text, resolve);
        }),
      finishLong: longGate.resolve,
      loadModel,
    };
  }

  async function startLanes(fake: ReturnType<typeof lanes>): Promise<InferenceHost> {
    return start({
      modelsDir: await makeModelsDir(['alpha', 'beta']),
      model: 'beta',
      pagedModelTypes: [],
      loadModel: fake.loadModel,
    });
  }

  function send(host: InferenceHost, path: string, model: string, text: string): Promise<number> {
    const body =
      path === '/v1/responses'
        ? { model, input: text }
        : { model, messages: [{ role: 'user', content: text }], max_tokens: 8 };
    return fetch(`${host.url}${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    }).then(async (res) => (await res.text(), res.status));
  }

  /** Settles on whichever comes first: `started`, or a request parked for the writer slot. */
  async function startedOrParked(host: InferenceHost, started: Promise<unknown>): Promise<'started' | 'parked'> {
    let done = false;
    const parked = (async () => {
      while (!done && host.server.modelWork.waitingWriters === 0) await new Promise((r) => setImmediate(r));
      return 'parked' as const;
    })();
    const first = await Promise.race([started.then(() => 'started' as const), parked]);
    done = true;
    return first;
  }

  // Mutation: `residentSessionRegistry` ignores `bindLoadedModel` → red ('parked').
  // Mutation (responses, count_tokens): that endpoint keeps `registry.getSessionRegistry` → red.
  it.each(['/v1/messages', '/v1/responses', '/v1/messages/count_tokens'])(
    '%s with an alias starts beside a running turn',
    async (path) => {
      const fake = lanes();
      const host = await startLanes(fake);
      const long = send(host, '/v1/messages', 'beta', 'long turn');
      await fake.entered('long');

      const alias = send(host, path, 'mlx-local', 'title please');
      const started = path === '/v1/messages/count_tokens' ? alias : fake.entered('title');
      expect(await startedOrParked(host, started)).toBe('started');
      expect(host.server.modelWork.waitingWriters).toBe(0);

      fake.finishLong();
      expect(await long).toBe(200);
      // The stand-in has no chat template, so a count answers 501: it was dispatched, not parked.
      expect(await alias).toBe(path === '/v1/messages/count_tokens' ? 501 : 200);
      expect(fake.loads).toHaveLength(1);
    },
  );

  // Mutation: `residentSessionRegistry` ignores `bindLoadedModel` → red ('parked').
  it('two alias requests at once both start beside a running turn, with no load', async () => {
    const fake = lanes();
    const host = await startLanes(fake);
    const long = send(host, '/v1/messages', 'beta', 'long turn');
    await fake.entered('long');

    const first = send(host, '/v1/messages', 'mlx-local', 'title one');
    const second = send(host, '/v1/messages', 'mlx-local', 'title two');
    const both = Promise.all([fake.entered('title one'), fake.entered('title two')]);
    expect(await startedOrParked(host, both)).toBe('started');

    fake.finishLong();
    expect(await Promise.all([long, first, second])).toEqual([200, 200, 200]);
    expect(fake.loads).toHaveLength(1);
    expect(fake.turns.filter((turn) => turn.text.includes('title')).map((turn) => turn.load)).toEqual([0, 0]);
  });

  // Mutation: `residentSessionRegistry` ignores a held or queued writer → red (the alias answers 400).
  it('an alias that arrives behind a queued swap runs on the new model', async () => {
    const fake = lanes();
    const host = await startLanes(fake);
    const long = send(host, '/v1/messages', 'beta', 'long turn');
    await fake.entered('long');

    const swap = send(host, '/v1/messages', 'alpha', 'swap turn');
    while (host.server.modelWork.waitingWriters === 0) await new Promise((r) => setImmediate(r));
    const alias = send(host, '/v1/messages', 'mlx-local', 'title please');
    while (host.server.modelWork.waitingWriters < 2 && host.server.registry.get('mlx-local') === undefined)
      await new Promise((r) => setImmediate(r));

    fake.finishLong();
    expect(await Promise.all([long, swap, alias])).toEqual([200, 200, 200]);
    expect(fake.loads.map((path) => path.slice(path.lastIndexOf('/') + 1))).toEqual(['beta', 'alpha']);
    expect(fake.turns.find((turn) => turn.text.includes('title'))?.load).toBe(1);
  });

  // Mutation: the residency guard removed from `bindLoadedAlias` → red (500).
  it('an alias with nothing loaded loads under the writer slot, again after a release', async () => {
    const fake = lanes();
    const host = await startLanes(fake);
    expect(await send(host, '/v1/messages', 'mlx-local', 'title please')).toBe(200);
    expect(fake.loads).toHaveLength(1);
    expect(host.health().lastLoad).toMatchObject({ ok: true });

    expect((await fetch(`${host.url}/v1/memory/release`, { method: 'POST' })).status).toBe(200);
    expect(host.server.registry.list()).toHaveLength(0);
    expect(await send(host, '/v1/messages', 'mlx-local', 'title again')).toBe(200);
    expect(fake.loads).toHaveLength(2);
  });
});
