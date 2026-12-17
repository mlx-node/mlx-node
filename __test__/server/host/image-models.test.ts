import { mkdtemp, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { discoverImageModels, findImageFiles, missingImageRoles } from '../../../packages/image/src/catalog.js';
import { planImageLoad, type ImageMemory } from '../../../packages/server/src/host/image-models.js';
import { createInferenceHost } from '../../../packages/server/src/host/index.js';
import type { ImagePipeline } from '../../../packages/server/src/image-registry.js';

const GIB = 1024 ** 3;
const roots: string[] = [];
afterEach(async () => {
  await Promise.all(roots.splice(0).map((root) => rm(root, { recursive: true, force: true })));
});

async function folder(files: string[]): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), 'image-models-'));
  roots.push(root);
  for (const file of files) {
    await mkdir(join(root, file, '..'), { recursive: true });
    await writeFile(join(root, file), 'x');
  }
  return root;
}

const SHARED = [
  'vl/Qwen2.5-VL-7B-Instruct-Q6_K.gguf',
  'vl/mmproj-BF16.gguf',
  'base/vae/config.json',
  'base/vae/diffusion_pytorch_model.safetensors',
  'base/tokenizer/vocab.json',
  'base/tokenizer/merges.txt',
];
const CREATE = [
  'create/qwen-image-2512-Q6_K.gguf',
  'create-fast/Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors',
];
const EDIT = [
  'edit/qwen-image-edit-2511-Q6_K.gguf',
  'edit-fast/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors',
];

describe('the image model finder', () => {
  it('lists a model only when every file is there', async () => {
    const root = await folder([...SHARED, ...CREATE, EDIT[0]!]);
    expect((await discoverImageModels(root)).map((m) => [m.name, m.task])).toEqual([['Qwen-Image-2512', 'create']]);
    expect(missingImageRoles('edit', await findImageFiles(root))).toEqual(['editFastLora']);
  });

  it('counts a projector only beside its text encoder, and no 8-step LoRA', async () => {
    const root = await folder([
      'other/mmproj-F16.gguf',
      'vl/Qwen2.5-VL-7B-Instruct-Q6_K.gguf',
      'fast/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors',
      '.hidden/qwen-image-2512-Q6_K.gguf',
    ]);
    expect(Object.keys(await findImageFiles(root))).toEqual(['textEncoder']);
  });

  it('takes the text encoder that has a projector before one that has none', async () => {
    const root = await folder(['a-mine/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf', ...SHARED, ...EDIT]);
    const files = await findImageFiles(root);
    expect(missingImageRoles('edit', files)).toEqual([]);
    expect(files.textEncoder).toBe(join(root, 'vl/Qwen2.5-VL-7B-Instruct-Q6_K.gguf'));
  });
});

describe('the memory plan of an image load', () => {
  const sizes = {
    createTransformer: 18 * GIB,
    createFastLora: 1 * GIB,
    textEncoder: 6 * GIB,
    vae: 0.25 * GIB,
  };
  const memory = (over: Partial<ImageMemory>): ImageMemory => ({
    totalBytes: 128 * GIB,
    activeBytes: 0,
    wiredLimitBytes: 110 * GIB,
    availableBytes: () => 100 * GIB,
    ...over,
  });

  it('keeps a chat model that fits beside the pictures', () => {
    expect(planImageLoad(sizes, memory({ activeBytes: 40 * GIB }))).toEqual({
      offload: false,
      needBytes: 29.25 * GIB,
      releaseChat: false,
    });
  });

  it('releases the chat model when both are too much, by the limit or by what is free', () => {
    expect(planImageLoad(sizes, memory({ activeBytes: 80 * GIB })).releaseChat).toBe(true);
    expect(planImageLoad(sizes, memory({ availableBytes: () => 20 * GIB })).releaseChat).toBe(true);
    expect(planImageLoad(sizes, memory({ availableBytes: () => undefined })).releaseChat).toBe(false);
  });

  it('loads one stage at a time on a small machine', () => {
    const plan = planImageLoad(sizes, memory({ totalBytes: 32 * GIB, wiredLimitBytes: 0 }));
    expect(plan).toEqual({ offload: true, needBytes: 23 * GIB, releaseChat: true });
  });
});

describe.runIf(process.platform === 'darwin' && process.arch === 'arm64')('an inference host with image models', () => {
  const pipeline = (): ImagePipeline & { dispose: ReturnType<typeof vi.fn<ImagePipeline['dispose']>> } => {
    const draw = async () => ({
      png: Buffer.from('png'),
      thumbnail: Buffer.from('thumb'),
      width: 1024,
      height: 1024,
      seed: 1,
      steps: 4,
      encodeMs: 1,
      denoiseMs: 1,
      decodeMs: 1,
    });
    return { generate: draw, edit: draw, dispose: vi.fn<ImagePipeline['dispose']>(async () => {}) };
  };
  const roomy = (): ImageMemory => ({
    totalBytes: 128 * GIB,
    activeBytes: 0,
    wiredLimitBytes: 110 * GIB,
    availableBytes: () => 100 * GIB,
  });

  it('lists them, never binds one, and frees the pipeline on unload', async () => {
    const root = await folder([...SHARED, ...CREATE, ...EDIT]);
    const logDir = join(root, '.logs');
    const made: ReturnType<typeof pipeline>[] = [];
    const load = vi.fn(async () => {
      made.push(pipeline());
      return made.at(-1)!;
    });
    const host = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      loadImagePipeline: load,
      imageMemory: roomy,
      logDir,
    });
    try {
      expect(host.imageModels.map((m) => m.name)).toEqual(['Qwen-Image-2512', 'Qwen-Image-Edit-2511']);
      expect(host.models).toEqual([]);
      expect(host.boundModel).toBeNull();
      const rows = await (await fetch(`${host.url}/v1/models`)).json();
      expect(rows.data.map((row: { id: string; task: string }) => [row.id, row.task])).toEqual([
        ['Qwen-Image-2512', 'text-to-image'],
        ['Qwen-Image-Edit-2511', 'image-to-image'],
      ]);
      const draw = (body: object, path = 'generations') =>
        fetch(`${host.url}/v1/images/${path}`, { method: 'POST', body: JSON.stringify({ prompt: 'x', ...body }) });
      expect((await draw({ model: 'Qwen-Image-2512', prompt: 'SECRET_WORDS' })).status).toBe(200);
      const images = [{ b64_json: Buffer.from('picture').toString('base64') }];
      expect((await draw({ model: 'Qwen-Image-Edit-2511', images }, 'edits')).status).toBe(200);
      expect(made[0]!.dispose).toHaveBeenCalledTimes(1);
      expect(load.mock.calls.map((call: unknown[]) => call.slice(1))).toEqual([
        ['fast', false],
        ['fast', false],
      ]);
      const unloaded = await (await fetch(`${host.url}/v1/models/unload`, { method: 'POST' })).json();
      expect(JSON.stringify(unloaded)).toContain('Qwen-Image-Edit-2511');
      expect(made[1]!.dispose).toHaveBeenCalledTimes(1);
    } finally {
      await host.close();
    }
    const files = await readdir(logDir);
    const logs = (await Promise.all(files.map((file) => readFile(join(logDir, file), 'utf8')))).join('\n');
    expect(logs).toContain('"imageMetrics":{"state":"completed","model":"Qwen-Image-2512"');
    expect(logs).not.toContain('SECRET_WORDS');
    expect(logs).not.toContain(Buffer.from('picture').toString('base64'));
    expect(logs).not.toContain('b64_json');
  });

  it('refuses a load that has too little free memory', async () => {
    const root = await folder([...SHARED, ...CREATE]);
    const load = vi.fn(async () => pipeline());
    const host = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      loadImagePipeline: load,
      imageMemory: () => ({ ...roomy(), availableBytes: () => GIB }),
    });
    try {
      const answer = await fetch(`${host.url}/v1/images/generations`, {
        method: 'POST',
        body: JSON.stringify({ model: 'Qwen-Image-2512', prompt: 'x' }),
      });
      expect(answer.status).toBe(503);
      expect((await answer.json()).error.code).toBe('out_of_memory');
      expect(load).not.toHaveBeenCalled();
    } finally {
      await host.close();
    }
  });
});
