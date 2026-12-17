import { chmod, mkdtemp, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

const imageModuleMocks = vi.hoisted(() => ({
  loadQwenImage: vi.fn(),
  generateImage: vi.fn(),
  editImages: vi.fn(),
}));

vi.mock('@mlx-node/image', () => imageModuleMocks);

vi.mock('@mlx-node/core', () => ({
  __internal__: { clearCache: () => {} },
  coldCacheDrain: () => {},
  estimateQwen35ContextWindow: () => null,
  estimateQwen4ExpContextWindow: () => null,
  hostRuntimeStats: () => null,
  memoryStats: () => ({ active: 0, peak: 0, cache: 0, wiredLimit: 0 }),
  releaseNativeGgufLease: () => {},
  setResidencyKeepAlive: () => {},
  sweepCacheLeftovers: () => {},
}));

vi.mock('@mlx-node/lm', () => ({
  loadModel: async () => {
    throw new Error('unexpected chat model load');
  },
  PagedConfigOverrideManager: class {
    async resolve(path: string): Promise<string> {
      return path;
    }
    claimPreparedLease(): undefined {
      return undefined;
    }
    async cleanup(): Promise<void> {}
  },
  supportsAutomaticDFlash2: () => false,
}));

import { discoverImageModels, findImageFiles, missingImageRoles } from '../../../packages/image/src/catalog.js';
import { loadImagePipeline, planImageLoad, type ImageMemory } from '../../../packages/server/src/host/image-models.js';
import { createInferenceHost } from '../../../packages/server/src/host/index.js';
import type { ImagePipeline } from '../../../packages/server/src/image-registry.js';

const GIB = 1024 ** 3;
const roots: string[] = [];
afterEach(async () => {
  imageModuleMocks.loadQwenImage.mockReset();
  imageModuleMocks.generateImage.mockReset();
  imageModuleMocks.editImages.mockReset();
  await Promise.all(roots.splice(0).map((root) => rm(root, { recursive: true, force: true })));
});

const VAE_21_CONFIG = JSON.stringify({ _class_name: 'AutoencoderKLQwenImage21', z_dim: 64, out_channels: 4 });
const VAE_2512_CONFIG = JSON.stringify({ _class_name: 'AutoencoderKLQwenImage', z_dim: 16, out_channels: 3 });

function ggufString(text: string): Buffer {
  const bytes = Buffer.from(text, 'utf8');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(bytes.length), 0);
  return Buffer.concat([len, bytes]);
}

function ggufKv(key: string, value: string | boolean | number): Buffer {
  const type = Buffer.alloc(4);
  if (typeof value === 'string') {
    type.writeUInt32LE(8, 0);
    return Buffer.concat([ggufString(key), type, ggufString(value)]);
  }
  if (typeof value === 'boolean') {
    type.writeUInt32LE(7, 0);
    return Buffer.concat([ggufString(key), type, Buffer.from([value ? 1 : 0])]);
  }
  type.writeUInt32LE(4, 0);
  const num = Buffer.alloc(4);
  num.writeUInt32LE(value, 0);
  return Buffer.concat([ggufString(key), type, num]);
}

function buildGguf(
  entries: readonly (readonly [string, string | boolean | number])[],
  opts: { version?: number; tensorCount?: bigint } = {},
): Buffer {
  const header = Buffer.alloc(24);
  header.write('GGUF', 0, 'latin1');
  header.writeUInt32LE(opts.version ?? 3, 4);
  header.writeBigUInt64LE(opts.tensorCount ?? 1n, 8);
  header.writeBigUInt64LE(BigInt(entries.length), 16);
  return Buffer.concat([header, ...entries.map(([key, value]) => ggufKv(key, value))]);
}

const VALID_MMPROJ_GGUF = buildGguf([
  ['general.architecture', 'clip'],
  ['clip.has_vision_encoder', true],
  ['clip.projector_type', 'qwen3vl_merger'],
]);

async function folder(files: (string | readonly [string, string | Buffer])[]): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), 'image-models-'));
  roots.push(root);
  for (const item of files) {
    let file: string;
    let content: string | Buffer;
    if (typeof item === 'string') {
      file = item;
      const name = basename(item).toLowerCase();
      content = item.endsWith('vae/config.json')
        ? VAE_21_CONFIG
        : name.startsWith('mmproj') && name.endsWith('.gguf')
          ? VALID_MMPROJ_GGUF
          : 'x';
    } else {
      [file, content] = item;
    }
    await mkdir(join(root, file, '..'), { recursive: true });
    await writeFile(join(root, file), content);
  }
  return root;
}

const CREATE_FILES = [
  'dit/qwen-image-2.1-Q8_0.gguf',
  'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf',
  'base/vae/config.json',
  'base/vae/diffusion_pytorch_model.safetensors',
  'base/processor/vocab.json',
  'base/processor/merges.txt',
];
const PROJECTOR = 'vl/mmproj-BF16.gguf';
const ALL_FILES = [...CREATE_FILES, PROJECTOR];

describe('the image model finder', () => {
  it('lists create-only when projector is missing, and unified create+edit when all files are there', async () => {
    const createOnly = await folder(CREATE_FILES);
    expect((await discoverImageModels(createOnly)).map((m) => [m.name, m.tasks])).toEqual([
      ['Qwen-Image-2.1', ['create']],
    ]);
    expect(missingImageRoles('edit', await findImageFiles(createOnly))).toEqual(['visionProjector']);

    const full = await folder(ALL_FILES);
    expect((await discoverImageModels(full)).map((m) => [m.name, m.tasks])).toEqual([
      ['Qwen-Image-2.1', ['create', 'edit']],
    ]);
    expect(missingImageRoles('edit', await findImageFiles(full))).toEqual([]);
  });

  it('rejects legacy 16-channel 2512 VAE folders and picks a Qwen-Image-2.1 RGBA VAE', async () => {
    const legacyOnly = await folder([
      'dit/qwen-image-2.1-Q8_0.gguf',
      'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf',
      ['a-legacy/vae/config.json', VAE_2512_CONFIG],
      'a-legacy/vae/diffusion_pytorch_model.safetensors',
      'a-legacy/tokenizer/vocab.json',
      'a-legacy/tokenizer/merges.txt',
    ]);
    expect(await discoverImageModels(legacyOnly)).toEqual([]);
    expect(missingImageRoles('create', await findImageFiles(legacyOnly))).toEqual(['vae', 'tokenizer']);

    const both = await folder([
      ['a-legacy/vae/config.json', VAE_2512_CONFIG],
      'a-legacy/vae/diffusion_pytorch_model.safetensors',
      'a-legacy/tokenizer/vocab.json',
      'a-legacy/tokenizer/merges.txt',
      ...ALL_FILES,
    ]);
    const files = await findImageFiles(both);
    expect(files.vae).toBe(join(both, 'base/vae/diffusion_pytorch_model.safetensors'));
    expect(files.tokenizer).toBe(join(both, 'base/processor'));
  });

  it('counts a projector only beside its text encoder, and ignores legacy files and hidden folders', async () => {
    const root = await folder([
      'other/mmproj-F16.gguf',
      'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf',
      'legacy/qwen-image-2512-Q6_K.gguf',
      'legacy/Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors',
      '.hidden/qwen-image-2.1-Q8_0.gguf',
    ]);
    expect(Object.keys(await findImageFiles(root))).toEqual(['textEncoder']);
  });

  it('takes the text encoder that has a projector before one that has none', async () => {
    const root = await folder(['a-mine/Qwen3-VL-8B-Instruct-Q4_K_M.gguf', ...ALL_FILES]);
    const files = await findImageFiles(root);
    expect(missingImageRoles('edit', files)).toEqual([]);
    expect(files.textEncoder).toBe(join(root, 'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf'));
  });

  it('ignores corrupt, truncated, or incompatible mmproj files so create still works', async () => {
    const legacyProjector = buildGguf([
      ['general.architecture', 'clip'],
      ['clip.has_vision_encoder', true],
      ['clip.projector_type', 'qwen2.5vl_merger'],
    ]);
    const noVisionProjector = buildGguf([
      ['general.architecture', 'clip'],
      ['clip.has_vision_encoder', false],
      ['clip.projector_type', 'qwen3vl_merger'],
    ]);
    const wrongArch = buildGguf([['general.architecture', 'qwen3vl']]);
    const truncated = VALID_MMPROJ_GGUF.subarray(0, 40);

    for (const bad of [Buffer.from('not-a-gguf'), truncated, legacyProjector, noVisionProjector, wrongArch]) {
      const root = await folder([...CREATE_FILES, [PROJECTOR, bad]]);
      const files = await findImageFiles(root);
      expect(files.visionProjector).toBeUndefined();
      expect(files.textEncoder).toBe(join(root, 'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf'));
      expect((await discoverImageModels(root)).map((m) => [m.name, m.tasks])).toEqual([['Qwen-Image-2.1', ['create']]]);
    }

    // Skips an invalid mmproj that sorts first and selects a valid sibling projector.
    const mixed = await folder([...CREATE_FILES, ['vl/mmproj-A-corrupt.gguf', truncated], PROJECTOR]);
    const mixedFiles = await findImageFiles(mixed);
    expect(mixedFiles.visionProjector).toBe(join(mixed, PROJECTOR));
    expect((await discoverImageModels(mixed)).map((m) => [m.name, m.tasks])).toEqual([
      ['Qwen-Image-2.1', ['create', 'edit']],
    ]);

    // Handles scalar and array GGUF metadata KVs placed before the clip projector metadata.
    const floatArrayKv = (key: string, values: readonly number[]): Buffer => {
      const type = Buffer.alloc(4);
      type.writeUInt32LE(9, 0); // GGUF_TYPE_ARRAY
      const elemType = Buffer.alloc(4);
      elemType.writeUInt32LE(6, 0); // FLOAT32
      const count = Buffer.alloc(8);
      count.writeBigUInt64LE(BigInt(values.length), 0);
      const body = Buffer.alloc(values.length * 4);
      values.forEach((v, idx) => body.writeFloatLE(v, idx * 4));
      return Buffer.concat([ggufString(key), type, elemType, count, body]);
    };
    const header = Buffer.alloc(24);
    header.write('GGUF', 0, 'latin1');
    header.writeUInt32LE(3, 4);
    header.writeBigUInt64LE(12n, 8);
    header.writeBigUInt64LE(5n, 16);
    const withArrays = Buffer.concat([
      header,
      ggufKv('clip.vision.embedding_length', 1152),
      floatArrayKv('clip.vision.image_mean', [0.5, 0.5, 0.5]),
      ggufKv('general.architecture', 'clip'),
      ggufKv('clip.has_vision_encoder', true),
      ggufKv('clip.projector_type', 'qwen3vl_merger'),
    ]);
    const withArraysRoot = await folder([...CREATE_FILES, [PROJECTOR, withArrays]]);
    expect((await findImageFiles(withArraysRoot)).visionProjector).toBe(join(withArraysRoot, PROJECTOR));

    // Skips a mismatched-width projector (e.g. 4B projection_dim=2560) and selects the matching 8B (4096) sibling.
    const encoder8b = buildGguf([
      ['general.architecture', 'qwen3vl'],
      ['qwen3vl.embedding_length', 4096],
    ]);
    const proj4b = buildGguf([
      ['general.architecture', 'clip'],
      ['clip.has_vision_encoder', true],
      ['clip.projector_type', 'qwen3vl_merger'],
      ['clip.vision.projection_dim', 2560],
    ]);
    const proj8b = buildGguf([
      ['general.architecture', 'clip'],
      ['clip.has_vision_encoder', true],
      ['clip.projector_type', 'qwen3vl_merger'],
      ['clip.vision.projection_dim', 4096],
    ]);
    const widthRoot = await folder([
      'dit/qwen-image-2.1-Q8_0.gguf',
      ['vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf', encoder8b],
      ['vl/mmproj-A-4B.gguf', proj4b],
      ['vl/mmproj-B-8B.gguf', proj8b],
      'base/vae/config.json',
      'base/vae/diffusion_pytorch_model.safetensors',
      'base/processor/vocab.json',
      'base/processor/merges.txt',
    ]);
    expect((await findImageFiles(widthRoot)).visionProjector).toBe(join(widthRoot, 'vl/mmproj-B-8B.gguf'));

    // An unreadable optional projector (EACCES) stays local to edit discovery and does not fail the scan callback.
    if (process.getuid?.() !== 0) {
      const unreadableRoot = await folder([...CREATE_FILES, PROJECTOR]);
      const mmprojFull = join(unreadableRoot, PROJECTOR);
      await chmod(mmprojFull, 0o000);
      try {
        const failures: unknown[] = [];
        const files = await findImageFiles(unreadableRoot, (err) => failures.push(err));
        expect(failures).toEqual([]);
        expect(files.visionProjector).toBeUndefined();
        expect(files.textEncoder).toBe(join(unreadableRoot, 'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf'));
        expect(
          (await discoverImageModels(unreadableRoot, (err) => failures.push(err))).map((m) => [m.name, m.tasks]),
        ).toEqual([['Qwen-Image-2.1', ['create']]]);
        expect(failures).toEqual([]);
      } finally {
        await chmod(mmprojFull, 0o644);
      }
    }
  });
});

describe('loadImagePipeline vision projector fallback', () => {
  const sampleResult = {
    png: Buffer.from('png'),
    thumbnail: Buffer.from('thumb'),
    width: 1024,
    height: 1024,
    seed: 1,
    steps: 20,
    encodeMs: 1,
    denoiseMs: 1,
    decodeMs: 1,
  };

  it('retries without mmprojPath and runs in create-only mode when vision projector loading throws', async () => {
    const root = await folder(ALL_FILES);
    const [entry] = await discoverImageModels(root);
    const fakeModel = {
      dispose: vi.fn(async () => {}),
      isModelThreadHealthy: () => true,
      modelThreadPanicReason: () => null,
    };
    imageModuleMocks.loadQwenImage
      .mockRejectedValueOnce(new Error('truncated mmproj tensor payload'))
      .mockResolvedValueOnce(fakeModel);
    imageModuleMocks.generateImage.mockResolvedValueOnce(sampleResult);

    const loaded = await loadImagePipeline(entry!, 'fast', false);
    expect(loaded.tasks).toEqual(['create']);
    expect(imageModuleMocks.loadQwenImage).toHaveBeenCalledTimes(2);
    expect(imageModuleMocks.loadQwenImage.mock.calls[0]![0]).toMatchObject({
      mmprojPath: entry!.files.visionProjector,
    });
    expect(imageModuleMocks.loadQwenImage.mock.calls[1]![0]).not.toHaveProperty('mmprojPath');

    const controller = new AbortController();
    await expect(
      loaded.generate({ prompt: 'a fox', steps: 20 }, { signal: controller.signal, onStep: () => {} }),
    ).resolves.toEqual(sampleResult);
    await expect(
      loaded.edit(
        { prompt: 'edit', steps: 20, images: [Buffer.from('img')] },
        { signal: controller.signal, onStep: () => {} },
      ),
    ).rejects.toThrow('Qwen-Image-2.1 cannot edit because its vision projector could not be loaded');
    expect(imageModuleMocks.editImages).not.toHaveBeenCalled();
  });

  it('rethrows when both mmproj and create-only loads fail', async () => {
    const root = await folder(ALL_FILES);
    const [entry] = await discoverImageModels(root);
    imageModuleMocks.loadQwenImage
      .mockRejectedValueOnce(new Error('mmproj error'))
      .mockRejectedValueOnce(new Error('corrupt transformer'));

    await expect(loadImagePipeline(entry!, 'fast', false)).rejects.toThrow('corrupt transformer');
    expect(imageModuleMocks.loadQwenImage).toHaveBeenCalledTimes(2);
  });
});

describe('the memory plan of an image load', () => {
  const sizes = {
    transformer: 7.5 * GIB,
    textEncoder: 5 * GIB,
    visionProjector: 1.1 * GIB,
    vae: 1.3 * GIB,
  };
  const memory = (over: Partial<ImageMemory>): ImageMemory => ({
    totalBytes: 64 * GIB,
    activeBytes: 0,
    wiredLimitBytes: 54 * GIB,
    availableBytes: () => 50 * GIB,
    ...over,
  });

  it('keeps a chat model that fits beside the pictures', () => {
    expect(planImageLoad(sizes, memory({ activeBytes: 20 * GIB }))).toEqual({
      offload: false,
      needBytes: 18.9 * GIB,
      releaseChat: false,
    });
  });

  it('releases the chat model when both are too much, by the limit or by what is free', () => {
    expect(planImageLoad(sizes, memory({ activeBytes: 35 * GIB })).releaseChat).toBe(true);
    expect(planImageLoad(sizes, memory({ availableBytes: () => 15 * GIB })).releaseChat).toBe(true);
    expect(planImageLoad(sizes, memory({ availableBytes: () => undefined })).releaseChat).toBe(false);
  });

  it('loads one stage at a time beside the retained VAE below 32 GiB and stays resident at 32 GiB', () => {
    const small = planImageLoad(sizes, memory({ totalBytes: 16 * GIB, wiredLimitBytes: 0 }));
    expect(small).toEqual({ offload: true, needBytes: 12.8 * GIB, releaseChat: true });
    const resident = planImageLoad(sizes, memory({ totalBytes: 32 * GIB, wiredLimitBytes: 0 }));
    expect(resident.offload).toBe(false);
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
      steps: 20,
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

  it('lists unified Qwen-Image-2.1 once, serves create and edit without reloading, and frees on unload', async () => {
    const root = await folder(ALL_FILES);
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
      expect(host.imageModels.map((m) => [m.name, m.tasks])).toEqual([['Qwen-Image-2.1', ['create', 'edit']]]);
      expect(host.models).toEqual([]);
      expect(host.boundModel).toBeNull();
      const rows = await (await fetch(`${host.url}/v1/models`)).json();
      expect(rows.data.map((row: { id: string; task: string }) => [row.id, row.task])).toEqual([
        ['Qwen-Image-2.1', 'text-to-image'],
      ]);
      const draw = (body: object, path = 'generations') =>
        fetch(`${host.url}/v1/images/${path}`, { method: 'POST', body: JSON.stringify({ prompt: 'x', ...body }) });
      expect((await draw({ model: 'Qwen-Image-2.1', prompt: 'SECRET_WORDS' })).status).toBe(200);
      const images = [{ b64_json: Buffer.from('picture').toString('base64') }];
      expect((await draw({ model: 'Qwen-Image-2.1', speed: 'fine', images }, 'edits')).status).toBe(200);
      expect(load).toHaveBeenCalledTimes(1);
      expect(made[0]!.dispose).not.toHaveBeenCalled();
      expect(load.mock.calls.map((call: unknown[]) => call.slice(1))).toEqual([['fast', false]]);
      const unloaded = await (await fetch(`${host.url}/v1/models/unload`, { method: 'POST' })).json();
      expect(JSON.stringify(unloaded)).toContain('Qwen-Image-2.1');
      expect(made[0]!.dispose).toHaveBeenCalledTimes(1);
    } finally {
      await host.close();
    }
    const files = await readdir(logDir);
    const logs = (await Promise.all(files.map((file) => readFile(join(logDir, file), 'utf8')))).join('\n');
    expect(logs).toContain('"imageMetrics":{"state":"completed","model":"Qwen-Image-2.1"');
    expect(logs).not.toContain('SECRET_WORDS');
    expect(logs).not.toContain(Buffer.from('picture').toString('base64'));
    expect(logs).not.toContain('b64_json');
  });

  it('refuses /v1/images/edits when the vision projector is missing', async () => {
    const root = await folder(CREATE_FILES);
    const load = vi.fn(async () => pipeline());
    const host = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      loadImagePipeline: load,
      imageMemory: roomy,
    });
    try {
      const images = [{ b64_json: Buffer.from('picture').toString('base64') }];
      const answer = await fetch(`${host.url}/v1/images/edits`, {
        method: 'POST',
        body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt: 'x', images }),
      });
      expect(answer.status).toBe(400);
      expect((await answer.json()).error.code).toBe('model_capability_mismatch');
      expect(load).not.toHaveBeenCalled();
    } finally {
      await host.close();
    }
  });

  it('refuses a load that has too little free memory', async () => {
    const root = await folder(CREATE_FILES);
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
        body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt: 'x' }),
      });
      expect(answer.status).toBe(503);
      expect((await answer.json()).error.code).toBe('out_of_memory');
      expect(load).not.toHaveBeenCalled();
    } finally {
      await host.close();
    }
  });

  it('serves create without reloading when a broken vision projector triggers create-only fallback, and reloads once fixed', async () => {
    const root = await folder(ALL_FILES);
    let projectorFixed = false;
    const load = vi.fn(async () => {
      const base = pipeline();
      return projectorFixed ? base : { ...base, tasks: ['create'] as const };
    });
    const host = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      loadImagePipeline: load,
      imageMemory: roomy,
    });
    try {
      const draw = (body: object, path = 'generations') =>
        fetch(`${host.url}/v1/images/${path}`, { method: 'POST', body: JSON.stringify({ prompt: 'x', ...body }) });

      expect((await draw({ model: 'Qwen-Image-2.1' })).status).toBe(200);
      expect((await draw({ model: 'Qwen-Image-2.1' })).status).toBe(200);
      expect(load).toHaveBeenCalledTimes(1);

      const state = await (await fetch(`${host.url}/v1/images/state`)).json();
      expect(state.resident).toMatchObject({ model: 'Qwen-Image-2.1', tasks: ['create'] });

      const images = [{ b64_json: Buffer.from('picture').toString('base64') }];
      const refused = await draw({ model: 'Qwen-Image-2.1', images }, 'edits');
      expect(refused.status).toBe(400);
      expect((await refused.json()).error.code).toBe('model_capability_mismatch');
      // Unchanged broken projector must not trigger a pointless reload loop.
      expect(load).toHaveBeenCalledTimes(1);

      // Replacing the projector file on disk allows edit to reload and succeed.
      projectorFixed = true;
      await writeFile(join(root, PROJECTOR), Buffer.concat([VALID_MMPROJ_GGUF, Buffer.alloc(64)]));
      expect((await draw({ model: 'Qwen-Image-2.1', images }, 'edits')).status).toBe(200);
      expect(load).toHaveBeenCalledTimes(2);
    } finally {
      await host.close();
    }
  });
});
