import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { chmod, mkdir, mkdtemp, rename, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { LoadableModel } from '@mlx-node/lm';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

/** Holds a scan open after it read the folder: the window a commit, a close or a second call can fall into. */
const scan = vi.hoisted(() => ({ gate: null as Promise<void> | null, count: 0 }));
vi.mock('../../../packages/server/src/host/discover.js', async (original) => {
  const actual = await original<typeof import('../../../packages/server/src/host/discover.js')>();
  return {
    ...actual,
    discoverModels: async (...args: Parameters<typeof actual.discoverModels>) => {
      const found = await actual.discoverModels(...args);
      scan.count += 1;
      await scan.gate;
      return found;
    },
  };
});

import {
  createInferenceHost,
  InferenceHostClosedError,
  ModelNotFoundError,
  NoModelsDiscoveredError,
  type InferenceHost,
  type InferenceHostOptions,
} from '../../../packages/server/src/host/index.js';

const NO_MODELS = 'No models on this device yet. Download one first.';

let root: string;
let host: InferenceHost | undefined;
const anthropicModel = process.env.ANTHROPIC_MODEL;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'mlx-host-refresh-'));
  scan.gate = null;
  scan.count = 0;
  delete process.env.ANTHROPIC_MODEL;
});
afterEach(async () => {
  scan.gate = null;
  await host?.close({ timeoutMs: 250 }).catch(() => undefined);
  host = undefined;
  if (anthropicModel === undefined) delete process.env.ANTHROPIC_MODEL;
  else process.env.ANTHROPIC_MODEL = anthropicModel;
  await rm(root, { recursive: true, force: true });
});

/** Synchronous, so a test can place it between two steps of a scan. */
function install(name: string, modelType = 'qwen3_5', dir = root): void {
  mkdirSync(join(dir, name));
  const rerank = modelType === 'rerank';
  const config = rerank
    ? { model_type: 'xlm-roberta', architectures: ['XLMRobertaForSequenceClassification'] }
    : { model_type: modelType };
  writeFileSync(join(dir, name, 'config.json'), JSON.stringify(config));
  writeFileSync(join(dir, name, 'model.safetensors'), 'not-real-weights');
  if (rerank)
    for (const file of ['tokenizer.json', 'tokenizer_config.json']) writeFileSync(join(dir, name, file), '{}');
}
const uninstall = (name: string): void => rmSync(join(root, name), { recursive: true });

/** A GGUF file that names its architecture and nothing else. */
function ggufHeader(architecture: string): Buffer {
  const text = (value: string): Buffer => {
    const length = Buffer.alloc(8);
    length.writeBigUInt64LE(BigInt(value.length));
    return Buffer.concat([length, Buffer.from(value)]);
  };
  const header = Buffer.alloc(24);
  header.write('GGUF');
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(1n, 16);
  const stringType = Buffer.alloc(4);
  stringType.writeUInt32LE(8);
  return Buffer.concat([header, text('general.architecture'), stringType, text(architecture)]);
}

function gate(): () => void {
  let open!: () => void;
  scan.gate = new Promise<void>((resolve) => {
    open = () => {
      scan.gate = null;
      resolve();
    };
  });
  return open;
}

const loaded: string[] = [];
async function start(opts: InferenceHostOptions = {}): Promise<InferenceHost> {
  loaded.length = 0;
  host = await createInferenceHost({
    port: 0,
    disableStore: true,
    sweepOrphanTempRoots: false,
    modelsDir: root,
    estimateContextWindow: async () => null,
    loadModel: async (path) => {
      loaded.push(path.slice(root.length + 1));
      return {} as unknown as LoadableModel;
    },
    ...opts,
  });
  return host;
}

const listed = async (): Promise<string[]> => {
  const body = (await (await fetch(`${host!.url}/v1/models`)).json()) as { data: { id: string }[] };
  return body.data.map((m) => m.id);
};
const post = (path: string, body: unknown = {}): Promise<Response> =>
  fetch(`${host!.url}${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });

describe('a host that may start empty', () => {
  it('starts, stays healthy, and answers every model route with the same clear 404', async () => {
    // Also with a model named for `mlx launch`: it is not here yet, and that is no reason to stop.
    process.env.ANTHROPIC_MODEL = 'ghost';
    await start({ allowEmpty: true });
    expect([host!.boundModel, host!.models, await listed()]).toEqual([null, [], []]);
    expect((await (await fetch(`${host!.url}/health`)).json()).status).toBe('ok');

    const messages = [{ role: 'user', content: 'hi' }];
    for (const path of ['/v1/messages', '/v1/messages/count_tokens']) {
      const res = await post(path, { model: 'any', max_tokens: 8, messages });
      expect([res.status, await res.json()]).toEqual([
        404,
        { type: 'error', error: { type: 'not_found_error', message: NO_MODELS } },
      ]);
    }
    for (const [path, body] of [
      ['/v1/responses', { model: 'any', input: 'hi' }],
      ['/v1/systemone', { model: 'any' }],
      ['/v1/rerank', { model: 'any', query: 'q', documents: ['d'] }],
      ['/v1/audio/speech', { model: 'any', input: 'hi', voice: 'v' }],
    ] as const) {
      const res = await post(path, body);
      const { error } = (await res.json()) as { error: { message: string; type: string } };
      expect([path, res.status, error.message]).toEqual([path, 404, NO_MODELS]);
    }
    await expect(host!.loadModel('any')).rejects.toBeInstanceOf(ModelNotFoundError);
    expect((await (await fetch(`${host!.url}/health`)).json()).status).toBe('ok');
  });

  it('with only a reranker, a chat request gets a 404 that says what is missing', async () => {
    install('rank', 'rerank');
    await start({ allowEmpty: true });
    expect(host!.boundModel).toBe('rank');
    const res = await post('/v1/messages', { model: 'any', max_tokens: 8, messages: [{ role: 'user', content: 'x' }] });
    expect([res.status, (await res.json()).error.message]).toEqual([
      404,
      'No chat models on this device yet. Download one first.',
    ]);
  });

  it('without the option it still throws, and a folder that could not be read throws its own error with it', async () => {
    await expect(start()).rejects.toBeInstanceOf(NoModelsDiscoveredError);
    if (process.platform === 'win32' || process.getuid?.() === 0) return;
    install('locked');
    await chmod(join(root, 'locked', 'config.json'), 0o000);
    await expect(start({ allowEmpty: true })).rejects.toMatchObject({ cause: { code: 'EACCES' } });
  });

  it('a folder with no valid model in it is no reason to stop', async () => {
    mkdirSync(join(root, 'odd'));
    writeFileSync(join(root, 'odd', 'config.json'), JSON.stringify({ model_type: 'qwen3_asr' }));
    writeFileSync(join(root, 'odd', 'model.safetensors'), 'x');
    for (const file of ['tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json'])
      writeFileSync(join(root, 'odd', file), '{}');
    await start({ allowEmpty: true });
    expect(host!.boundModel).toBeNull();
  });
});

describe('refreshModels', () => {
  it('serves a model that arrived, through the route, and reports the new list once', async () => {
    const changed = vi.fn();
    await start({ allowEmpty: true, onModelsChanged: (models) => changed(models.map((m) => m.name)) });
    install('beta');
    const res = await post('/v1/models/refresh');
    expect([res.status, await res.json()]).toEqual([200, { models: 1 }]);
    expect([host!.boundModel, await listed()]).toEqual(['beta', ['beta']]);

    install('alpha');
    install('rank', 'rerank');
    expect(await (await post('/v1/models/refresh')).json()).toEqual({ models: 3 });
    // The default stays the model it was, not the first one of the new list.
    expect(host!.boundModel).toBe('beta');
    expect(host!.rerankModels.map((m) => m.name)).toEqual(['rank']);
    await host!.refreshModels();
    expect(changed.mock.calls).toEqual([[['beta']], [['alpha', 'beta']]]);

    await host!.loadModel('alpha');
    expect(loaded).toEqual(['alpha']);
    expect((await fetch(`${host!.url}/v1/models/refresh`)).status).toBe(405);
  });

  // Mutation: count the list as told before the callback ended → red (the retry answers 200 and writes nothing).
  it('answers after the callback ended, and calls it again after it failed though the list is the same', async () => {
    const told: string[][] = [];
    let fails = true;
    await start({
      allowEmpty: true,
      onModelsChanged: async (models) => {
        await new Promise((resolve) => setTimeout(resolve, 5));
        if (fails) throw new Error('disk full');
        told.push(models.map((m) => m.name));
      },
    });
    install('alpha');
    expect((await post('/v1/models/refresh')).status).toBe(500);
    expect(await listed()).toEqual(['alpha']);
    fails = false;
    expect(await (await post('/v1/models/refresh')).json()).toEqual({ models: 1 });
    await host!.refreshModels();
    expect(told).toEqual([['alpha']]);
  });

  it('needs the token', async () => {
    install('alpha');
    await start({ authToken: 'secret' });
    expect((await post('/v1/models/refresh')).status).toBe(401);
    const ok = await fetch(`${host!.url}/v1/models/refresh`, { method: 'POST', headers: { 'x-api-key': 'secret' } });
    expect(ok.status).toBe(200);
  });

  it('a loaded model that left the folder keeps serving and is still named by the unload', async () => {
    install('alpha');
    install('beta');
    await start();
    await host!.loadModel('beta');
    uninstall('beta');
    await host!.refreshModels();
    expect(await listed()).toEqual(['alpha']);
    expect(host!.server.registry.get('beta')).toBeDefined();
    await expect(host!.loadModel('beta')).rejects.toBeInstanceOf(ModelNotFoundError);
    expect(await (await post('/v1/models/unload')).json()).toEqual({ unloaded: ['beta'] });
    expect(host!.server.registry.get('beta')).toBeUndefined();
  });

  it('waits for no load and no turn, and the load it ran beside ends as it would have', async () => {
    install('alpha');
    let finish: (() => void) | undefined;
    await start({
      loadModel: () =>
        new Promise((resolve) => {
          finish = () => resolve({} as unknown as LoadableModel);
        }),
    });
    const load = host!.loadModel('alpha');
    await vi.waitFor(() => expect(finish).toBeDefined());
    install('beta');
    uninstall('alpha');
    expect(await (await post('/v1/models/refresh')).json()).toEqual({ models: 1 });
    expect(host!.health().status).toBe('loading');
    finish!();
    await load;
    expect(host!.server.registry.get('alpha')).toBeDefined();

    let endTurn!: () => void;
    const turn = host!.server.modelWork.withInference(() => new Promise<void>((resolve) => (endTurn = resolve)));
    uninstall('beta');
    install('gamma');
    await host!.refreshModels();
    expect([await listed(), host!.server.modelWork.readerCount]).toEqual([['gamma'], 1]);
    endTurn();
    await turn;
  });

  // Mutation: no second look at the list behind the writer slot → the chat model loads.
  it('a request that waited for a turn while its model went does not load another one in its place', async () => {
    install('chat');
    install('rank', 'rerank');
    const loadRerankModel = vi.fn();
    await start({ loadRerankModel });
    let endTurn!: () => void;
    const turn = host!.server.modelWork.withInference(() => new Promise<void>((resolve) => (endTurn = resolve)));
    const rerank = post('/v1/rerank', { model: 'rank', query: 'q', documents: ['d'] });
    const direct = host!.loadModel('rank');
    await vi.waitFor(() => expect(host!.server.modelWork.waitingWriters).toBe(2));
    uninstall('rank');
    await host!.refreshModels();
    endTurn();
    await turn;
    expect((await rerank).status).toBe(503);
    await expect(direct).rejects.toBeInstanceOf(ModelNotFoundError);
    expect([loaded, loadRerankModel.mock.calls]).toEqual([[], []]);
  });

  // Mutation: joining the scan in progress → `late` is missing.
  it('calls made during a scan share one more scan, which sees what was there when they called', async () => {
    install('alpha');
    await start();
    const open = gate();
    const before = scan.count;
    const first = host!.refreshModels();
    await vi.waitFor(() => expect(scan.count).toBe(before + 1));
    install('late');
    const second = host!.refreshModels();
    const third = host!.refreshModels();
    open();
    await first;
    expect(await listed()).toEqual(['alpha']);
    await Promise.all([second, third]);
    expect(await listed()).toEqual(['alpha', 'late']);
    expect(scan.count).toBe(before + 2);
  });

  it('a scan that ends after the close began changes nothing and reports nothing', async () => {
    install('alpha');
    const onModelsChanged = vi.fn();
    const closing = await start({ onModelsChanged });
    const open = gate();
    install('late');
    const before = scan.count;
    const refresh = closing.refreshModels();
    await vi.waitFor(() => expect(scan.count).toBe(before + 1));
    const closed = closing.close({ timeoutMs: 250 });
    open();
    await expect(refresh).rejects.toBeInstanceOf(InferenceHostClosedError);
    await closed;
    await expect(closing.refreshModels()).rejects.toBeInstanceOf(InferenceHostClosedError);
    expect(closing.models.map((m) => m.name)).toEqual(['alpha']);
    expect(onModelsChanged).not.toHaveBeenCalled();
  });

  it.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
    'an entry that could not be read changes nothing, also for the models it could read',
    async () => {
      install('alpha');
      const onModelsChanged = vi.fn();
      await start({ onModelsChanged });
      install('beta');
      await chmod(join(root, 'alpha', 'config.json'), 0o000);
      const logged = vi.spyOn(console, 'error').mockImplementation(() => {});
      const res = await post('/v1/models/refresh');
      expect(res.status).toBe(500);
      // The answer can go to another device: the log has the path, the answer does not.
      expect(await res.text()).not.toContain(root);
      expect(String(logged.mock.calls[0]?.[1])).toContain(root);
      logged.mockRestore();
      expect(await listed()).toEqual(['alpha']);
      await chmod(join(root, 'alpha', 'config.json'), 0o600);
      await host!.refreshModels();
      expect(await listed()).toEqual(['alpha', 'beta']);
      expect(onModelsChanged).toHaveBeenCalledTimes(1);
    },
  );

  // Mutation: no `stat` of the folder → the list is empty after the disk went.
  it.skipIf(process.platform === 'win32')('a models folder whose disk went keeps the list', async () => {
    const disk = join(root, 'disk');
    await mkdir(disk);
    install('alpha', 'qwen3_5', disk);
    await symlink(disk, join(root, 'models'));
    await start({ modelsDir: join(root, 'models') });
    await rename(disk, join(root, 'gone'));
    await expect(host!.refreshModels()).rejects.toMatchObject({ code: 'ENOENT' });
    expect(await listed()).toEqual(['alpha']);

    await rename(join(root, 'gone'), disk);
    const open = gate();
    const before = scan.count;
    const refresh = host!.refreshModels();
    await vi.waitFor(() => expect(scan.count).toBe(before + 1));
    await rename(disk, join(root, 'gone'));
    await mkdir(disk);
    open();
    await expect(refresh).rejects.toThrow('was replaced while it was read');
    expect(await listed()).toEqual(['alpha']);
  });

  it('a chat file and a reranker folder of one name change nothing', async () => {
    install('alpha');
    await start();
    install('same-Q4_K_XL', 'rerank');
    await writeFile(join(root, 'same-Q4_K_XL.gguf'), ggufHeader('qwen35'));
    await expect(host!.refreshModels()).rejects.toThrow('conflicting capabilities');
    expect(await listed()).toEqual(['alpha']);
  });

  it('prices only the entries that are new', async () => {
    install('alpha');
    const priced: string[] = [];
    await start({
      estimateContextWindow: async (path) => {
        priced.push(path.slice(root.length + 1));
        return { windowTokens: 4096, bound: 'memory' };
      },
    });
    await vi.waitFor(() => expect(priced).toEqual(['alpha']));
    install('beta');
    await host!.refreshModels();
    await vi.waitFor(() => expect(priced).toEqual(['alpha', 'beta']));
    const body = (await (await fetch(`${host!.url}/v1/models`)).json()) as { data: { context_window: number }[] };
    expect(body.data.map((m) => m.context_window)).toEqual([4096, 4096]);
  });
});
