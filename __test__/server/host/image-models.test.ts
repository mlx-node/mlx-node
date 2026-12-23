import { chmod, mkdtemp, mkdir, readdir, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join, sep } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

const fsProbeHook = vi.hoisted(() => ({
  onOpen: null as null | ((path: string) => Error | null),
  onRead: null as null | ((path: string) => Error | null),
  onStat: null as null | ((path: string) => Error | null),
  statSize: null as null | ((path: string) => number | null),
}));

vi.mock('node:fs/promises', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs/promises')>();
  const open: typeof real.open = async (path, ...rest) => {
    const target = String(path);
    const openErr = fsProbeHook.onOpen?.(target);
    if (openErr !== null && openErr !== undefined) throw openErr;
    const fh = await real.open(path, ...rest);
    if (fsProbeHook.onRead === null) return fh;
    const origRead = fh.read.bind(fh);
    fh.read = (async (...args: Parameters<typeof fh.read>) => {
      const readErr = fsProbeHook.onRead?.(target);
      if (readErr !== null && readErr !== undefined) throw readErr;
      return origRead(...args);
    }) as typeof fh.read;
    return fh;
  };
  const stat: typeof real.stat = (async (path: Parameters<typeof real.stat>[0], ...rest: unknown[]) => {
    const target = String(path);
    const statErr = fsProbeHook.onStat?.(target);
    if (statErr !== null && statErr !== undefined) throw statErr;
    const result = await (real.stat as (...args: unknown[]) => ReturnType<typeof real.stat>)(path, ...rest);
    const fakeSize = fsProbeHook.statSize?.(target);
    if (fakeSize !== null && fakeSize !== undefined) {
      return Object.assign(Object.create(Object.getPrototypeOf(result)), result, { size: fakeSize });
    }
    return result;
  }) as typeof real.stat;
  const mocked = { ...real, open, stat };
  return { ...mocked, default: mocked };
});

const imageModuleMocks = vi.hoisted(() => ({
  loadQwenImage: vi.fn(),
  generateImage: vi.fn(),
  editImages: vi.fn(),
  loadPromptRewriter: vi.fn(),
}));

vi.mock('@mlx-node/image', () => imageModuleMocks);

const coreModuleMocks = vi.hoisted(() => ({
  clearCache: vi.fn(),
  getRuntimeCapabilities: vi.fn<() => { backend: string; isUnifiedMemory?: boolean; totalMemoryBytes?: number }>(
    () => ({
      backend: process.platform === 'darwin' ? 'metal' : 'cuda',
      isUnifiedMemory: process.platform === 'darwin',
      totalMemoryBytes: 64 * 1024 ** 3,
    }),
  ),
  hostRuntimeStats: vi.fn<() => { hostAvailableBytes?: number } | null>(() => null),
  memoryStats: vi.fn<() => { active: number; peak: number; cache: number; wiredLimit: number; kvPool?: number }>(
    () => ({ active: 0, peak: 0, cache: 0, wiredLimit: 0 }),
  ),
  queryFreeDeviceMemoryBytes: vi.fn<() => number | null>(() => null),
}));

vi.mock('@mlx-node/core', () => ({
  __internal__: { clearCache: () => coreModuleMocks.clearCache() },
  coldCacheDrain: () => {},
  estimateQwen35ContextWindow: () => null,
  estimateQwen4ExpContextWindow: () => null,
  getRuntimeCapabilities: () => coreModuleMocks.getRuntimeCapabilities(),
  hostRuntimeStats: () => coreModuleMocks.hostRuntimeStats(),
  memoryStats: () => coreModuleMocks.memoryStats(),
  queryFreeDeviceMemoryBytes: () => coreModuleMocks.queryFreeDeviceMemoryBytes(),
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

import {
  discoverImageModels,
  findImageFiles,
  isValidVisionProjectorGguf,
  missingImageRoles,
} from '../../../packages/image/src/catalog.js';
import {
  canCoResidePromptRewriters,
  hasDiffusionHeadroom,
  imageCapability,
  loadImagePipeline,
  loadImagePromptRewriter,
  machineMemory,
  planImageLoad,
  planPromptRewriterLoad,
  type ImageMemory,
} from '../../../packages/server/src/host/image-models.js';
import { createInferenceHost, runsImageModels } from '../../../packages/server/src/host/index.js';
import type { ImagePipeline, ImagePromptRewriter } from '../../../packages/server/src/image-registry.js';
import { ModelRegistry } from '../../../packages/server/src/registry.js';

const GIB = 1024 ** 3;
const roots: string[] = [];
afterEach(async () => {
  fsProbeHook.onOpen = null;
  fsProbeHook.onRead = null;
  fsProbeHook.onStat = null;
  fsProbeHook.statSize = null;
  imageModuleMocks.loadQwenImage.mockReset();
  imageModuleMocks.generateImage.mockReset();
  imageModuleMocks.editImages.mockReset();
  imageModuleMocks.loadPromptRewriter.mockReset();
  coreModuleMocks.clearCache.mockReset();
  coreModuleMocks.getRuntimeCapabilities.mockReset();
  coreModuleMocks.getRuntimeCapabilities.mockImplementation(() => ({
    backend: process.platform === 'darwin' ? 'metal' : 'cuda',
    isUnifiedMemory: process.platform === 'darwin',
    totalMemoryBytes: 64 * 1024 ** 3,
  }));
  coreModuleMocks.hostRuntimeStats.mockReset();
  coreModuleMocks.hostRuntimeStats.mockReturnValue(null);
  coreModuleMocks.memoryStats.mockReset();
  coreModuleMocks.memoryStats.mockReturnValue({ active: 0, peak: 0, cache: 0, wiredLimit: 0 });
  coreModuleMocks.queryFreeDeviceMemoryBytes.mockReset();
  coreModuleMocks.queryFreeDeviceMemoryBytes.mockReturnValue(null);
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

  it('caches repeated scans and immediately picks up hot-installed, replaced, chmodded, and deleted files', async () => {
    const root = await folder([...CREATE_FILES]);
    const first = await findImageFiles(root);
    expect(first.visionProjector).toBeUndefined();
    // Mutating caller's returned object must not affect subsequent cached calls.
    first.visionProjector = 'tampered';
    expect((await findImageFiles(root)).visionProjector).toBeUndefined();

    // Hot-installing a valid projector invalidates cache immediately.
    const projectorFull = join(root, PROJECTOR);
    await writeFile(projectorFull, VALID_MMPROJ_GGUF);
    expect((await findImageFiles(root)).visionProjector).toBe(projectorFull);

    // Replacing projector in-place with corrupt bytes invalidates cache immediately.
    await writeFile(projectorFull, Buffer.from('corrupt-bytes'));
    expect((await findImageFiles(root)).visionProjector).toBeUndefined();

    // Restoring valid projector + chmod 000 -> 644 invalidates immediately on permission change.
    await writeFile(projectorFull, VALID_MMPROJ_GGUF);
    expect((await findImageFiles(root)).visionProjector).toBe(projectorFull);
    if (process.getuid?.() !== 0) {
      await chmod(projectorFull, 0o000);
      try {
        expect((await findImageFiles(root)).visionProjector).toBeUndefined();
      } finally {
        await chmod(projectorFull, 0o644);
      }
      expect((await findImageFiles(root)).visionProjector).toBe(projectorFull);
    }

    // Deleting the projector invalidates cache immediately.
    await rm(projectorFull);
    expect((await findImageFiles(root)).visionProjector).toBeUndefined();

    // Replacing a legacy 2512 VAE config in-place with a 2.1 RGBA config invalidates immediately.
    const vaeConfig = join(root, 'base/vae/config.json');
    await writeFile(vaeConfig, VAE_2512_CONFIG);
    expect((await findImageFiles(root)).vae).toBeUndefined();
    await writeFile(vaeConfig, VAE_21_CONFIG);
    expect((await findImageFiles(root)).vae).toBe(join(root, 'base/vae/diffusion_pytorch_model.safetensors'));

    // Filling a previously empty transformer file in-place invalidates immediately.
    const ditPath = join(root, 'dit/qwen-image-2.1-Q8_0.gguf');
    await writeFile(ditPath, '');
    expect((await findImageFiles(root)).transformer).toBeUndefined();
    await writeFile(ditPath, 'weights');
    expect((await findImageFiles(root)).transformer).toBe(ditPath);
  });

  it('does not cache degraded discovery when projector open or read hits a transient I/O failure', async () => {
    const root = await folder(ALL_FILES);
    const projectorFull = join(root, PROJECTOR);
    const beforeStamp = await stat(projectorFull, { bigint: true });

    // Scan 1: transient `open` EBUSY on the projector still discovers create-only without calling onFailure.
    let failOpen = true;
    fsProbeHook.onOpen = (target) => {
      if (failOpen && target === projectorFull) {
        return Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY', errno: -16 });
      }
      return null;
    };
    const openFailures: unknown[] = [];
    const scan1 = await findImageFiles(root, (err) => openFailures.push(err));
    expect(openFailures).toEqual([]);
    expect(scan1.visionProjector).toBeUndefined();
    expect(scan1.textEncoder).toBe(join(root, 'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf'));
    expect(scan1.transformer).toBe(join(root, 'dit/qwen-image-2.1-Q8_0.gguf'));

    // Scan 2: once the transient failure clears (with identical file stamps on disk), edit discovery recovers.
    failOpen = false;
    fsProbeHook.onOpen = null;
    const afterOpenStamp = await stat(projectorFull, { bigint: true });
    expect(afterOpenStamp.mtimeNs).toBe(beforeStamp.mtimeNs);
    expect(afterOpenStamp.ctimeNs).toBe(beforeStamp.ctimeNs);
    expect(afterOpenStamp.ino).toBe(beforeStamp.ino);
    const scan2 = await findImageFiles(root);
    expect(scan2.visionProjector).toBe(projectorFull);
    expect((await discoverImageModels(root)).map((m) => [m.name, m.tasks])).toEqual([
      ['Qwen-Image-2.1', ['create', 'edit']],
    ]);

    // Repeat with a fresh folder for a transient `fh.read` EIO failure after `open` succeeds.
    const readRoot = await folder(ALL_FILES);
    const readProjector = join(readRoot, PROJECTOR);
    const readBeforeStamp = await stat(readProjector, { bigint: true });
    let failRead = true;
    fsProbeHook.onRead = (target) => {
      if (failRead && target === readProjector) {
        return Object.assign(new Error('EIO: i/o error, read'), { code: 'EIO', errno: -5 });
      }
      return null;
    };
    const readFailures: unknown[] = [];
    const readScan1 = await findImageFiles(readRoot, (err) => readFailures.push(err));
    expect(readFailures).toEqual([]);
    expect(readScan1.visionProjector).toBeUndefined();
    expect(readScan1.transformer).toBe(join(readRoot, 'dit/qwen-image-2.1-Q8_0.gguf'));

    failRead = false;
    fsProbeHook.onRead = null;
    const readAfterStamp = await stat(readProjector, { bigint: true });
    expect(readAfterStamp.mtimeNs).toBe(readBeforeStamp.mtimeNs);
    expect(readAfterStamp.ctimeNs).toBe(readBeforeStamp.ctimeNs);
    expect(readAfterStamp.ino).toBe(readBeforeStamp.ino);
    const readScan2 = await findImageFiles(readRoot);
    expect(readScan2.visionProjector).toBe(readProjector);

    // Direct `isValidVisionProjectorGguf` also does not cache transient I/O errors under unchanged stamps.
    const directRoot = await folder(ALL_FILES);
    const directProjector = join(directRoot, PROJECTOR);
    fsProbeHook.onOpen = (target) =>
      target === directProjector
        ? Object.assign(new Error('EMFILE: too many open files'), { code: 'EMFILE', errno: -24 })
        : null;
    expect(await isValidVisionProjectorGguf(directProjector)).toBe(false);
    fsProbeHook.onOpen = null;
    expect(await isValidVisionProjectorGguf(directProjector)).toBe(true);
    expect(await isValidVisionProjectorGguf(join(directRoot, 'missing-mmproj.gguf'))).toBe(false);
  });

  it('does not cache mismatched projector pairing when text-encoder header probe hits a transient I/O failure', async () => {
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
    const root = await folder([
      'dit/qwen-image-2.1-Q8_0.gguf',
      ['vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf', encoder8b],
      ['vl/mmproj-A-4B.gguf', proj4b],
      ['vl/mmproj-B-8B.gguf', proj8b],
      'base/vae/config.json',
      'base/vae/diffusion_pytorch_model.safetensors',
      'base/processor/vocab.json',
      'base/processor/merges.txt',
    ]);
    const encoderPath = join(root, 'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf');
    const beforeStamp = await stat(encoderPath, { bigint: true });

    fsProbeHook.onOpen = (target) =>
      target === encoderPath ? Object.assign(new Error('EIO: i/o error, open'), { code: 'EIO', errno: -5 }) : null;
    const failures: unknown[] = [];
    const scan1 = await findImageFiles(root, (err) => failures.push(err));
    expect(failures).toEqual([]);
    expect(scan1.visionProjector).toBeUndefined();

    fsProbeHook.onOpen = null;
    const afterStamp = await stat(encoderPath, { bigint: true });
    expect(afterStamp.mtimeNs).toBe(beforeStamp.mtimeNs);
    const scan2 = await findImageFiles(root);
    expect(scan2.visionProjector).toBe(join(root, 'vl/mmproj-B-8B.gguf'));

    // An unreadable spare sibling encoder must not trigger `onFailure` or block pairing the healthy encoder.
    const multiRoot = await folder([
      'dit/qwen-image-2.1-Q8_0.gguf',
      ['vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf', encoder8b],
      ['vl/Qwen3-VL-8B-Instruct-Q8_0.gguf', encoder8b],
      ['vl/mmproj-B-8B.gguf', proj8b],
      'base/vae/config.json',
      'base/vae/diffusion_pytorch_model.safetensors',
      'base/processor/vocab.json',
      'base/processor/merges.txt',
    ]);
    const brokenSpare = join(multiRoot, 'vl/Qwen3-VL-8B-Instruct-Q8_0.gguf');
    fsProbeHook.onOpen = (target) =>
      target === brokenSpare ? Object.assign(new Error('EIO: i/o error, open'), { code: 'EIO', errno: -5 }) : null;
    const multiFailures: unknown[] = [];
    const multiScan = await findImageFiles(multiRoot, (err) => multiFailures.push(err));
    expect(multiFailures).toEqual([]);
    expect(multiScan.textEncoder).toBe(join(multiRoot, 'vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf'));
    expect(multiScan.visionProjector).toBe(join(multiRoot, 'vl/mmproj-B-8B.gguf'));
  });

  it('preserves processor-first discovery when tokenizer/ has I/O errors and recovers processor after transient fallback', async () => {
    // 1. Valid processor/ + unreadable tokenizer/ (EIO on stat inside tokenizer/):
    //    processor/ wins immediately without touching tokenizer/ or reporting a failure.
    const root = await folder([...CREATE_FILES, 'base/tokenizer/vocab.json', 'base/tokenizer/merges.txt']);
    const tokenizerPrefix = `${join(root, 'base/tokenizer')}${sep}`;
    const touchedTokenizerPaths: string[] = [];
    fsProbeHook.onStat = (target) => {
      if (target.startsWith(tokenizerPrefix)) {
        touchedTokenizerPaths.push(target);
        return Object.assign(new Error('EIO: i/o error, stat'), { code: 'EIO', errno: -5 });
      }
      return null;
    };

    const failures: unknown[] = [];
    const scan1 = await findImageFiles(root, (err) => failures.push(err));
    expect(failures).toEqual([]);
    expect(touchedTokenizerPaths).toEqual([]);
    expect(scan1.vae).toBe(join(root, 'base/vae/diffusion_pytorch_model.safetensors'));
    expect(scan1.tokenizer).toBe(join(root, 'base/processor'));
    expect((await discoverImageModels(root, (err) => failures.push(err))).map((m) => [m.name, m.tasks])).toEqual([
      ['Qwen-Image-2.1', ['create']],
    ]);

    // Unchanged stamps on disk still discover the model cleanly without touching tokenizer/.
    const scan2 = await findImageFiles(root, (err) => failures.push(err));
    expect(failures).toEqual([]);
    expect(touchedTokenizerPaths).toEqual([]);
    expect(scan2.vae).toBe(join(root, 'base/vae/diffusion_pytorch_model.safetensors'));
    expect(scan2.tokenizer).toBe(join(root, 'base/processor'));

    // 2. Transient EIO inside processor/ falls back to valid tokenizer/ without failing discovery or caching,
    //    then recovers processor/ once the transient error clears under unchanged stamps.
    const fallbackRoot = await folder([...CREATE_FILES, 'base/tokenizer/vocab.json', 'base/tokenizer/merges.txt']);
    const processorVocab = join(fallbackRoot, 'base/processor/vocab.json');
    fsProbeHook.onStat = null;
    const beforeStamp = await stat(processorVocab, { bigint: true });

    fsProbeHook.onStat = (target) =>
      target === processorVocab ? Object.assign(new Error('EIO: i/o error, stat'), { code: 'EIO', errno: -5 }) : null;
    const fallbackFailures: unknown[] = [];
    const degraded = await findImageFiles(fallbackRoot, (err) => fallbackFailures.push(err));
    expect(fallbackFailures).toEqual([]);
    expect(degraded.vae).toBe(join(fallbackRoot, 'base/vae/diffusion_pytorch_model.safetensors'));
    expect(degraded.tokenizer).toBe(join(fallbackRoot, 'base/tokenizer'));

    fsProbeHook.onStat = null;
    const afterStamp = await stat(processorVocab, { bigint: true });
    expect(afterStamp.mtimeNs).toBe(beforeStamp.mtimeNs);
    expect(afterStamp.ctimeNs).toBe(beforeStamp.ctimeNs);
    expect(afterStamp.ino).toBe(beforeStamp.ino);
    const recovered = await findImageFiles(fallbackRoot, (err) => fallbackFailures.push(err));
    expect(fallbackFailures).toEqual([]);
    expect(recovered.tokenizer).toBe(join(fallbackRoot, 'base/processor'));

    // 3. When processor/ hits an I/O error and no valid fallback tokenizer exists, report the failure.
    const brokenRoot = await folder([...CREATE_FILES, 'base/tokenizer/vocab.json']);
    const brokenVocab = join(brokenRoot, 'base/processor/vocab.json');
    fsProbeHook.onStat = (target) =>
      target === brokenVocab ? Object.assign(new Error('EIO: i/o error, stat'), { code: 'EIO', errno: -5 }) : null;
    const brokenFailures: unknown[] = [];
    const broken = await findImageFiles(brokenRoot, (err) => brokenFailures.push(err));
    expect(brokenFailures).toHaveLength(1);
    expect(broken.vae).toBeUndefined();
    expect(broken.tokenizer).toBeUndefined();
  });

  it('invalidates the discovery cache when a symlinked regular file target is replaced by a model directory', async () => {
    const root = await folder(CREATE_FILES.filter((file) => !file.startsWith('dit/')));
    const targetParent = await mkdtemp(join(tmpdir(), 'mlx-image-symlink-target-'));
    roots.push(targetParent);
    const targetPath = join(targetParent, 'payload');
    await writeFile(targetPath, 'placeholder');
    await symlink(targetPath, join(root, 'linked-dit'));

    const scan1 = await findImageFiles(root);
    expect(scan1.transformer).toBeUndefined();

    // Replace the symlink target itself without modifying `root` or the symlink entry.
    await rm(targetPath);
    await mkdir(targetPath, { recursive: true });
    await writeFile(join(targetPath, 'qwen-image-2.1-Q8_0.gguf'), 'x');

    const scan2 = await findImageFiles(root);
    expect(scan2.transformer).toBe(join(root, 'linked-dit/qwen-image-2.1-Q8_0.gguf'));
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

  it('falls back to create-only when a truncated projector fails with native vision projector (mmproj) context', async () => {
    const root = await folder(ALL_FILES);
    const [entry] = await discoverImageModels(root);
    const fakeModel = {
      dispose: vi.fn(async () => {}),
      isModelThreadHealthy: () => true,
      modelThreadPanicReason: () => null,
    };
    imageModuleMocks.loadQwenImage
      .mockRejectedValueOnce(
        new Error(
          `Failed to load vision projector (mmproj) ${entry!.files.visionProjector}: Failed to read tensor name: failed to fill whole buffer`,
        ),
      )
      .mockResolvedValueOnce(fakeModel);

    const loaded = await loadImagePipeline(entry!, 'fast', false);
    expect(loaded.tasks).toEqual(['create']);
    expect(imageModuleMocks.loadQwenImage).toHaveBeenCalledTimes(2);
    expect(imageModuleMocks.loadQwenImage.mock.calls[0]![0]).toMatchObject({
      mmprojPath: entry!.files.visionProjector,
    });
    expect(imageModuleMocks.loadQwenImage.mock.calls[1]![0]).not.toHaveProperty('mmprojPath');
  });

  it('does not retry create-only on non-projector errors such as DiT OOM or corrupt transformer', async () => {
    const root = await folder(ALL_FILES);
    const [entry] = await discoverImageModels(root);
    for (const message of [
      '[METAL] Command buffer execution failed: Insufficient Memory',
      '[METAL] Insufficient Memory while loading vision weights',
      `[METAL] Insufficient Memory while loading vision projector (mmproj) ${entry!.files.visionProjector}`,
      'Failed to read tensor name: failed to fill whole buffer',
      'corrupt transformer GGUF header',
      'VAE safetensors file not found',
    ]) {
      imageModuleMocks.loadQwenImage.mockReset();
      imageModuleMocks.loadQwenImage.mockRejectedValueOnce(new Error(message));
      await expect(loadImagePipeline(entry!, 'fast', false)).rejects.toThrow(message);
      expect(imageModuleMocks.loadQwenImage).toHaveBeenCalledTimes(1);
    }

    // A generic projector basename (e.g. `model.gguf`) must not false-positive on a transformer error
    // naming a sibling file with the same basename in a different directory.
    imageModuleMocks.loadQwenImage.mockReset();
    const genericEntry = {
      ...entry!,
      files: {
        ...entry!.files,
        transformer: '/models/dit/model.gguf',
        visionProjector: '/models/vl/model.gguf',
      },
    };
    imageModuleMocks.loadQwenImage.mockRejectedValueOnce(
      new Error('Failed to parse GGUF /models/dit/model.gguf: Failed to read tensor name: failed to fill whole buffer'),
    );
    await expect(loadImagePipeline(genericEntry, 'fast', false)).rejects.toThrow('/models/dit/model.gguf');
    expect(imageModuleMocks.loadQwenImage).toHaveBeenCalledTimes(1);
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

  it('uses discrete CUDA VRAM total and free device memory in machineMemory(), and host RAM on unified CUDA', () => {
    coreModuleMocks.memoryStats.mockReturnValue({ active: 4 * GIB, peak: 4 * GIB, cache: 0, wiredLimit: 128 * GIB });
    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: false,
      totalMemoryBytes: 24 * GIB,
    });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockReturnValue(20 * GIB);
    coreModuleMocks.hostRuntimeStats.mockReturnValue({ hostAvailableBytes: 50 * GIB });

    const discrete = machineMemory();
    expect(discrete.totalBytes).toBe(24 * GIB);
    expect(discrete.activeBytes).toBe(4 * GIB);
    // Wired limit larger than discrete VRAM is ignored so planning uses dedicated VRAM capacity.
    expect(discrete.wiredLimitBytes).toBe(0);
    expect(discrete.unifiedMemory).toBe(false);
    expect(discrete.availableBytes()).toBe(20 * GIB);
    expect(planImageLoad(sizes, discrete).offload).toBe(true);

    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: true,
      totalMemoryBytes: 128 * GIB,
    });
    const unified = machineMemory();
    expect(unified.unifiedMemory).toBe(true);
    expect(unified.availableBytes()).toBe(50 * GIB);
    expect(unified.cacheBytes).toBeUndefined();
  });

  it('counts reclaimable MLX cache on discrete CUDA in planImageLoad()', () => {
    coreModuleMocks.memoryStats.mockReturnValue({ active: 2 * GIB, peak: 14 * GIB, cache: 12 * GIB, wiredLimit: 0 });
    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: false,
      totalMemoryBytes: 24 * GIB,
    });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockReturnValue(4 * GIB);

    const discrete = machineMemory();
    expect(discrete.cacheBytes).toBe(12 * GIB);
    expect(planImageLoad(sizes, discrete)).toEqual({
      offload: true,
      needBytes: 12.8 * GIB,
      releaseChat: false,
    });
  });

  it('trims MLX cache and admits the image model on discrete CUDA without evicting chat when cache suffices', async () => {
    const root = await folder(ALL_FILES);
    const entries = await discoverImageModels(root);
    let freeVram = 1 * GIB;
    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: false,
      totalMemoryBytes: 24 * GIB,
    });
    coreModuleMocks.memoryStats.mockReturnValue({ active: 2 * GIB, peak: 12 * GIB, cache: 10 * GIB, wiredLimit: 0 });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockImplementation(() => freeVram);
    coreModuleMocks.clearCache.mockImplementation(() => {
      freeVram = 11 * GIB;
    });

    const releaseChat = vi.fn(async () => {});
    const fakePipeline: ImagePipeline = {
      generate: vi.fn(),
      edit: vi.fn(),
      dispose: vi.fn(async () => {}),
    };
    const load = vi.fn(async () => fakePipeline);
    const registry = new ModelRegistry();
    const capability = imageCapability({
      entries: () => entries,
      registry,
      load,
      releaseChat,
    });

    await capability.resolve('Qwen-Image-2.1', 'fast');
    expect(coreModuleMocks.clearCache).toHaveBeenCalledTimes(1);
    expect(releaseChat).not.toHaveBeenCalled();
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith(entries[0], 'fast', true);
  });

  it('evicts chat on discrete CUDA when VRAM is still too low after trimming MLX cache', async () => {
    const root = await folder(ALL_FILES);
    const entries = await discoverImageModels(root);
    let freeVram = 1 * GIB;
    const events: string[] = [];
    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: false,
      totalMemoryBytes: 24 * GIB,
    });
    coreModuleMocks.memoryStats.mockReturnValue({ active: 2 * GIB, peak: 12 * GIB, cache: 10 * GIB, wiredLimit: 0 });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockImplementation(() => freeVram);
    coreModuleMocks.clearCache.mockImplementation(() => {
      events.push('clearCache');
      // Cache trim only frees 1 GiB -> still below the ~4 GiB needBytes.
      freeVram = 2 * GIB;
    });

    const releaseChat = vi.fn(async () => {
      events.push('releaseChat');
      freeVram = 5 * GIB;
    });
    const fakePipeline: ImagePipeline = {
      generate: vi.fn(),
      edit: vi.fn(),
      dispose: vi.fn(async () => {}),
    };
    const load = vi.fn(async () => fakePipeline);
    const registry = new ModelRegistry();
    const capability = imageCapability({
      entries: () => entries,
      registry,
      load,
      releaseChat,
    });

    await capability.resolve('Qwen-Image-2.1', 'fast');
    expect(events).toEqual(['clearCache', 'releaseChat']);
    expect(coreModuleMocks.clearCache).toHaveBeenCalledTimes(1);
    expect(releaseChat).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledTimes(1);
  });

  it('does not bypass admission when the post-trim VRAM probe fails (returns null/undefined)', async () => {
    const root = await folder(ALL_FILES);
    const entries = await discoverImageModels(root);
    let freeVram: number | null = 1 * GIB;
    const events: string[] = [];
    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: false,
      totalMemoryBytes: 24 * GIB,
    });
    coreModuleMocks.memoryStats.mockReturnValue({ active: 2 * GIB, peak: 12 * GIB, cache: 10 * GIB, wiredLimit: 0 });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockImplementation(() => freeVram);
    coreModuleMocks.clearCache.mockImplementation(() => {
      events.push('clearCache');
      // Simulate failed NVML/CUDA free-VRAM probe after trimming cache.
      freeVram = null;
    });

    const releaseChat = vi.fn(async () => {
      events.push('releaseChat');
      // Probe remains unavailable after releaseChat too.
      freeVram = null;
    });
    const fakePipeline: ImagePipeline = {
      generate: vi.fn(),
      edit: vi.fn(),
      dispose: vi.fn(async () => {}),
    };
    const load = vi.fn(async () => fakePipeline);
    const registry = new ModelRegistry();
    const capability = imageCapability({
      entries: () => entries,
      registry,
      load,
      releaseChat,
    });

    await expect(capability.resolve('Qwen-Image-2.1', 'fast')).rejects.toMatchObject({
      code: 'out_of_memory',
      status: 503,
    });
    expect(events).toEqual(['clearCache', 'releaseChat']);
    expect(coreModuleMocks.clearCache).toHaveBeenCalledTimes(1);
    expect(releaseChat).toHaveBeenCalledTimes(1);
    expect(load).not.toHaveBeenCalled();

    // When the post-trim probe fails transiently but recovers after releaseChat, loading proceeds.
    events.length = 0;
    freeVram = 1 * GIB;
    releaseChat.mockImplementationOnce(async () => {
      events.push('releaseChat');
      freeVram = 11 * GIB;
    });
    await capability.resolve('Qwen-Image-2.1', 'fast');
    expect(events).toEqual(['clearCache', 'releaseChat']);
    expect(load).toHaveBeenCalledTimes(1);
  });

  it('co-resides with a small chat model on 16 GiB discrete CUDA and evicts a large resident chat model', async () => {
    const root = await folder(ALL_FILES);
    const entries = await discoverImageModels(root);
    const entry = entries[0]!;
    const catalogSizes = {
      transformer: 7.12 * GIB,
      textEncoder: 5 * GIB,
      visionProjector: 1.1 * GIB,
      vae: 1.3 * GIB,
    };
    const fileSizeMap = new Map<string, number>([
      [entry.files.transformer!, catalogSizes.transformer],
      [entry.files.textEncoder!, catalogSizes.textEncoder],
      [entry.files.visionProjector!, catalogSizes.visionProjector],
      [entry.files.vae!, catalogSizes.vae],
    ]);
    fsProbeHook.statSize = (target) => fileSizeMap.get(target) ?? null;

    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: false,
      totalMemoryBytes: 16 * GIB,
    });

    // Small 1 GiB resident chat model + 14 GiB free VRAM on 16 GiB discrete CUDA: fits without evicting chat.
    coreModuleMocks.memoryStats.mockReturnValue({ active: 1 * GIB, peak: 1 * GIB, cache: 0, wiredLimit: 0 });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockReturnValue(14 * GIB);
    expect(planImageLoad(catalogSizes, machineMemory())).toEqual({
      offload: true,
      needBytes: 12.42 * GIB,
      releaseChat: false,
    });

    const releaseChat = vi.fn(async () => {});
    const fakePipeline: ImagePipeline = {
      generate: vi.fn(),
      edit: vi.fn(),
      dispose: vi.fn(async () => {}),
    };
    const load = vi.fn(async () => fakePipeline);
    const registry = new ModelRegistry();
    const capability = imageCapability({
      entries: () => entries,
      registry,
      load,
      releaseChat,
    });

    await capability.resolve('Qwen-Image-2.1', 'fast');
    expect(releaseChat).not.toHaveBeenCalled();
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith(entry, 'fast', true);

    // Large 8 GiB resident chat model on 16 GiB discrete CUDA: must evict chat even if free VRAM is unknown.
    await capability.disposeAll();
    load.mockClear();
    let freeVram: number | null = 7 * GIB;
    coreModuleMocks.memoryStats.mockReturnValue({ active: 8 * GIB, peak: 8 * GIB, cache: 0, wiredLimit: 0 });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockReturnValue(null);
    expect(planImageLoad(catalogSizes, machineMemory()).releaseChat).toBe(true);

    coreModuleMocks.queryFreeDeviceMemoryBytes.mockImplementation(() => freeVram);
    releaseChat.mockImplementationOnce(async () => {
      freeVram = 15 * GIB;
    });
    await capability.resolve('Qwen-Image-2.1', 'fast');
    expect(releaseChat).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith(entry, 'fast', true);

    // On discrete CUDA, if another GPU process still holds VRAM so free VRAM after eviction sits
    // between 60% and 100% of needBytes (e.g. 7.5 GiB < 12.42 GiB), admission must reject with 503
    // out_of_memory rather than applying macOS's 60% page-reclaim slack and calling load().
    await capability.disposeAll();
    load.mockClear();
    releaseChat.mockClear();
    freeVram = 7.5 * GIB;
    coreModuleMocks.memoryStats.mockReturnValue({ active: 0, peak: 0, cache: 0, wiredLimit: 0 });
    releaseChat.mockImplementationOnce(async () => {
      freeVram = 7.5 * GIB;
    });
    await expect(capability.resolve('Qwen-Image-2.1', 'fast')).rejects.toMatchObject({
      code: 'out_of_memory',
      status: 503,
    });
    expect(load).not.toHaveBeenCalled();
  });
});

describe.runIf(
  (process.platform === 'darwin' && process.arch === 'arm64') ||
    process.platform === 'win32' ||
    process.platform === 'linux',
)('an inference host with image models', () => {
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
      expect(load.mock.calls.map((call: unknown[]) => call.slice(1))).toEqual([['fine', false]]);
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

  it.runIf(process.platform === 'win32' || process.platform === 'linux')(
    'gates image model discovery on CUDA availability on Windows and Linux',
    async () => {
      coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
        backend: 'cuda',
        isUnifiedMemory: false,
        totalMemoryBytes: 24 * GIB,
      });
      expect(runsImageModels()).toBe(true);

      coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
        backend: 'cpu',
        isUnifiedMemory: true,
        totalMemoryBytes: 64 * GIB,
      });
      expect(runsImageModels()).toBe(false);

      const root = await folder(ALL_FILES);
      const host = await createInferenceHost({
        modelsDir: root,
        port: 0,
        disableStore: true,
        allowEmpty: true,
      });
      try {
        expect(host.imageModels).toEqual([]);
      } finally {
        await host.close();
      }
    },
  );

  it('plans prompt rewriter co-residency with per-rewriter resident cache state, and supports dual-slot planning', () => {
    const diffusionSizes = {
      transformer: 7.5 * GIB,
      textEncoder: 5 * GIB,
      visionProjector: 1.1 * GIB,
      vae: 1.3 * GIB,
    };
    const rewriterBytes = 3.5 * GIB;

    // 64 GiB unified: pipeline (14.9) + rewriter (3.5 + 1.5 resident) + max(4.0, 1.5) = 23.9 GiB <= 45.9 GiB, !offload -> co-resident!
    expect(
      planPromptRewriterLoad(rewriterBytes, diffusionSizes, {
        totalBytes: 64 * GIB,
        activeBytes: 0,
        wiredLimitBytes: 54 * GIB,
        availableBytes: () => 50 * GIB,
      }),
    ).toEqual({
      fits: true,
      coResident: true,
      needBytes: 6.5 * GIB,
      disposePipeline: false,
      releaseChat: false,
    });

    // Real Qwen-Image-2.1 catalog sizes (14.25 GiB pipeline, 8.87 GiB PE-T2I, 9.73 GiB PE-I2I):
    // 48 GiB unified fallback limit = 48 * 0.75 * 0.85 = 30.6 GiB:
    //   - single PE-T2I: 14.25 + (8.87 + 1.5) + 4.0 = 28.62 <= 30.6 -> fits!
    //   - single PE-I2I: 14.25 + (9.73 + 1.5) + 4.0 = 29.48 <= 30.6 -> fits!
    //   - dual PE-T2I + PE-I2I: 14.25 + (8.87 + 1.5) + (9.73 + 1.5) + 4.0 = 39.85 > 30.6 -> single-slot only.
    const catalogDiffusion = {
      transformer: 7.5 * GIB,
      textEncoder: 5.0 * GIB,
      visionProjector: 1.1 * GIB,
      vae: 0.65 * GIB,
    };
    const mem48: ImageMemory = {
      totalBytes: 48 * GIB,
      activeBytes: 0,
      wiredLimitBytes: 36 * GIB,
      availableBytes: () => 36 * GIB,
    };
    expect(planPromptRewriterLoad(8.87 * GIB, catalogDiffusion, mem48)).toMatchObject({
      fits: true,
      coResident: true,
      disposePipeline: false,
    });
    expect(planPromptRewriterLoad(9.73 * GIB, catalogDiffusion, mem48)).toMatchObject({
      fits: true,
      coResident: true,
      disposePipeline: false,
    });
    expect(canCoResidePromptRewriters([8.87 * GIB, 9.73 * GIB], catalogDiffusion, mem48)).toBe(false);

    // 64 GiB unified fallback limit = 40.8 GiB:
    //   - dual PE-T2I + PE-I2I: 14.25 + 18.60 + 2 * 1.5 + 4.0 = 39.85 <= 40.8 -> dual-slot co-resident!
    //   - adding another 1.0 GiB pushes combinedNeed to 40.85 > 40.8 (proves both 1.5 GiB resident pools are budgeted!).
    const mem64Fallback: ImageMemory = {
      totalBytes: 64 * GIB,
      activeBytes: 0,
      wiredLimitBytes: 48 * GIB,
      availableBytes: () => 48 * GIB,
    };
    expect(canCoResidePromptRewriters([8.87 * GIB, 9.73 * GIB], catalogDiffusion, mem64Fallback)).toBe(true);
    expect(canCoResidePromptRewriters([9.37 * GIB, 10.23 * GIB], catalogDiffusion, mem64Fallback)).toBe(false);

    // Tight-margin 48 GiB case (20.9 GiB pipeline + 5.5 GiB PE):
    //   - without resident KV/GDN overhead: 20.9 + 5.5 + 4.0 = 30.4 <= 30.6 (falsely accepted)
    //   - with 1.5 GiB resident overhead: 20.9 + (5.5 + 1.5) + 4.0 = 31.9 > 30.6 -> properly rejected!
    const heavyDiffusion = {
      transformer: 11 * GIB,
      textEncoder: 8.5 * GIB,
      visionProjector: 1.1 * GIB,
      vae: 0.3 * GIB,
    };
    expect(planPromptRewriterLoad(5.5 * GIB, heavyDiffusion, mem48)).toMatchObject({
      fits: true,
      coResident: false,
      disposePipeline: true,
    });
    // Dual rewriters on 64 GiB (20.9 + (5.5 + 1.5) + (6.5 + 1.5) + 4.0 = 39.9 <= 40.8) -> dual-slot co-resident!
    expect(canCoResidePromptRewriters([5.5 * GIB, 6.5 * GIB], heavyDiffusion, mem64Fallback)).toBe(true);
    // Boundary check for dual-slot resident overhead:
    //   20.9 + (6.0 + 1.5) + (7.0 + 1.5) + 4.0 = 40.9 > 40.8 (weights + 4.0 alone would be 37.9 <= 40.8!) -> rejected!
    expect(canCoResidePromptRewriters([6.0 * GIB, 7.0 * GIB], heavyDiffusion, mem64Fallback)).toBe(false);

    // 36 GiB unified: limit = 22.95 GiB.
    // Tight-margin 36 GiB case (14.9 GiB pipeline + 3.5 GiB PE):
    //   - without resident overhead: 14.9 + 3.5 + 4.0 = 22.4 <= 22.95
    //   - with 1.5 GiB resident overhead: 14.9 + (3.5 + 1.5) + 4.0 = 23.9 > 22.95 -> properly rejected!
    const mem36: ImageMemory = {
      totalBytes: 36 * GIB,
      activeBytes: 0,
      wiredLimitBytes: 0,
      availableBytes: () => 28 * GIB,
    };
    expect(planPromptRewriterLoad(rewriterBytes, diffusionSizes, mem36)).toEqual({
      fits: true,
      coResident: false,
      needBytes: 6.5 * GIB,
      disposePipeline: true,
      releaseChat: false,
    });
    // Light 2.5 GiB rewriter on 36 GiB: 14.9 + (2.5 + 1.5) + 4.0 = 22.9 <= 22.95 -> co-resident!
    expect(planPromptRewriterLoad(2.5 * GIB, diffusionSizes, mem36)).toEqual({
      fits: true,
      coResident: true,
      needBytes: 5.5 * GIB,
      disposePipeline: false,
      releaseChat: false,
    });

    // 32 GiB unified: sharedLimit = 20.4 GiB -> fits alone (6.5 <= 20.4), non-co-resident (23.9 > 20.4)!
    expect(
      planPromptRewriterLoad(rewriterBytes, diffusionSizes, {
        totalBytes: 32 * GIB,
        activeBytes: 0,
        wiredLimitBytes: 0,
        availableBytes: () => 24 * GIB,
      }),
    ).toMatchObject({
      fits: true,
      coResident: false,
      disposePipeline: true,
      releaseChat: false,
    });

    // 24 GiB unified: offload = true -> fits alone, non-co-resident!
    expect(
      planPromptRewriterLoad(rewriterBytes, diffusionSizes, {
        totalBytes: 24 * GIB,
        activeBytes: 0,
        wiredLimitBytes: 0,
        availableBytes: () => 18 * GIB,
      }),
    ).toMatchObject({
      fits: true,
      coResident: false,
      disposePipeline: true,
    });

    // 16 GiB unified with 9.5 GiB Q8_0 PE: needBytes = 12.5 GiB > 10.2 GiB limit -> fits: false!
    expect(
      planPromptRewriterLoad(9.5 * GIB, diffusionSizes, {
        totalBytes: 16 * GIB,
        activeBytes: 0,
        wiredLimitBytes: 0,
        availableBytes: () => 12 * GIB,
      }),
    ).toMatchObject({
      fits: false,
      coResident: false,
      needBytes: 12.5 * GIB,
      disposePipeline: true,
    });
  });

  it('checks warm diffusion headroom against active wired limit and free memory (including CUDA cache)', () => {
    // 48 GiB unified: limit = 30.6 GiB, minAvailable = 4.0 * 0.6 = 2.4 GiB.
    const mem48 = (over: Partial<ImageMemory> = {}): ImageMemory => ({
      totalBytes: 48 * GIB,
      activeBytes: 24 * GIB,
      wiredLimitBytes: 36 * GIB,
      unifiedMemory: true,
      availableBytes: () => 10 * GIB,
      ...over,
    });
    expect(hasDiffusionHeadroom(mem48())).toBe(true);
    expect(hasDiffusionHeadroom(mem48({ activeBytes: 26.5 * GIB }))).toBe(true);
    // Active bytes + 4.0 GiB working > 30.6 GiB limit -> insufficient headroom!
    expect(hasDiffusionHeadroom(mem48({ activeBytes: 26.7 * GIB }))).toBe(false);
    // Available memory below 2.4 GiB (0.6 * WORKING_BYTES) -> insufficient headroom!
    expect(hasDiffusionHeadroom(mem48({ availableBytes: () => 2.0 * GIB }))).toBe(false);
    expect(hasDiffusionHeadroom(mem48({ availableBytes: () => 2.4 * GIB }))).toBe(true);
    // Unknown available memory defers to active wired limit check.
    expect(hasDiffusionHeadroom(mem48({ availableBytes: () => undefined }))).toBe(true);

    // 48 GiB discrete CUDA: limit = 43.2 GiB, minAvailable = 4.0 GiB, counts reclaimable cacheBytes.
    const cuda48 = (over: Partial<ImageMemory> = {}): ImageMemory => ({
      totalBytes: 48 * GIB,
      activeBytes: 25 * GIB,
      cacheBytes: 0,
      wiredLimitBytes: 0,
      unifiedMemory: false,
      availableBytes: () => 8 * GIB,
      ...over,
    });
    expect(hasDiffusionHeadroom(cuda48())).toBe(true);
    expect(hasDiffusionHeadroom(cuda48({ activeBytes: 40 * GIB }))).toBe(false);
    expect(hasDiffusionHeadroom(cuda48({ availableBytes: () => 3.5 * GIB }))).toBe(false);
    // Reclaimable MLX allocator cache brings effective free VRAM above 4.0 GiB.
    expect(hasDiffusionHeadroom(cuda48({ availableBytes: () => 1.5 * GIB, cacheBytes: 3 * GIB }))).toBe(true);
  });

  it('counts paged kvPool in machineMemory().activeBytes for headroom checks and warm diffusion reclamation', async () => {
    // 64 GiB unified host: wiredLimit = 48 GiB -> sharedLimit = 40.8 GiB, healthy hostAvailableBytes = 20 GiB.
    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'metal',
      isUnifiedMemory: true,
      totalMemoryBytes: 64 * GIB,
    });
    coreModuleMocks.hostRuntimeStats.mockReturnValue({ hostAvailableBytes: 20 * GIB });

    // 1. MLX active = 36 GiB alone fits (36 + 4 = 40 <= 40.8); missing kvPool defaults safely to 0.
    coreModuleMocks.memoryStats.mockReturnValue({ active: 36 * GIB, peak: 36 * GIB, cache: 0, wiredLimit: 48 * GIB });
    const withoutKv = machineMemory();
    expect(withoutKv.activeBytes).toBe(36 * GIB);
    expect(hasDiffusionHeadroom(withoutKv)).toBe(true);

    // 2. When paged kvPool grows to 2 GiB, total resident memory is 38 GiB -> 38 + 4 = 42 > 40.8 -> headroom is false!
    let active = 36 * GIB;
    let kvPool = 2 * GIB;
    coreModuleMocks.memoryStats.mockImplementation(() => ({
      active,
      peak: active,
      cache: 0,
      wiredLimit: 48 * GIB,
      kvPool,
    }));
    const withKv = machineMemory();
    expect(withKv.activeBytes).toBe(38 * GIB);
    expect(hasDiffusionHeadroom(withKv)).toBe(false);

    // 3. Warm diffusion reclamation via default machineMemory() skips futile pre-eviction clearCache(),
    //    evicts the oldest prompt rewriter ('create'), keeps the warm pipeline & 'edit' rewriter, and restores headroom.
    const events: string[] = [];
    coreModuleMocks.clearCache.mockImplementation(() => {
      events.push('clearCache');
    });
    const registry = new ModelRegistry();
    const pipe = pipeline();
    registry.images.set({ name: 'Qwen-Image-2.1', tasks: ['create', 'edit'], speed: 'fine', pipeline: pipe });
    const createDispose = vi.fn(async () => {
      events.push('dispose:create');
      active = 27 * GIB;
      kvPool = 1 * GIB;
    });
    const editDispose = vi.fn(async () => {
      events.push('dispose:edit');
    });
    registry.images.setPromptRewriter({
      model: 'Qwen-Image-2.1',
      task: 'create',
      coResident: true,
      rewriter: { task: 'create', rewrite: vi.fn(), dispose: createDispose },
    });
    registry.images.setPromptRewriter({
      model: 'Qwen-Image-2.1',
      task: 'edit',
      coResident: true,
      rewriter: { task: 'edit', rewrite: vi.fn(), dispose: editDispose },
    });
    const capability = imageCapability({
      entries: () => [],
      registry,
      load: async () => pipe,
      releaseChat: async () => {},
    });

    expect(capability.hasDiffusionHeadroom()).toBe(false);
    await capability.reclaimDiffusionHeadroom();
    expect(events).toEqual(['dispose:create', 'clearCache']);
    expect(createDispose).toHaveBeenCalledTimes(1);
    expect(editDispose).not.toHaveBeenCalled();
    expect(pipe.dispose).not.toHaveBeenCalled();
    expect(registry.images.promptRewriters.map((r) => r.task)).toEqual(['edit']);
    expect(registry.images.resident).not.toBeNull();
    expect(capability.hasDiffusionHeadroom()).toBe(true);

    // 4. Discrete CUDA branch also includes kvPool in activeBytes:
    //    24 GiB VRAM -> sharedLimit = 21.6 GiB; active (16 GiB) + kvPool (2 GiB) = 18 GiB -> 18 + 4 = 22 > 21.6!
    coreModuleMocks.getRuntimeCapabilities.mockReturnValue({
      backend: 'cuda',
      isUnifiedMemory: false,
      totalMemoryBytes: 24 * GIB,
    });
    coreModuleMocks.queryFreeDeviceMemoryBytes.mockReturnValue(6 * GIB);
    coreModuleMocks.memoryStats.mockReturnValue({
      active: 16 * GIB,
      peak: 16 * GIB,
      cache: 0,
      wiredLimit: 0,
      kvPool: 2 * GIB,
    });
    const discreteWithKv = machineMemory();
    expect(discreteWithKv.activeBytes).toBe(18 * GIB);
    expect(hasDiffusionHeadroom(discreteWithKv)).toBe(false);
  });

  it('keeps prompt rewriter and diffusion pipeline co-resident on high-RAM hosts and disposes both on /v1/images/unload', async () => {
    const peCreate = 'pe/qwen-image-2.1-pe-t2i-Q4_K_M.gguf';
    const root = await folder([...ALL_FILES, peCreate]);
    const loadedPipelines: ReturnType<typeof pipeline>[] = [];
    const load = vi.fn(async () => {
      const p = pipeline();
      loadedPipelines.push(p);
      return p;
    });
    const rewriterDispose = vi.fn(async () => {});
    const rewriterRewrite = vi.fn(async ({ prompt }: { prompt: string }) => ({
      rawPrompt: prompt,
      rewrittenPrompt: `REWRITTEN: ${prompt}`,
      thinking: '',
      whRatio: '16:9',
      ratioFollow: '',
      parseOk: true,
      durationMs: 42,
    }));
    const loadRewriter = vi.fn(async (): Promise<ImagePromptRewriter> => ({
      task: 'create',
      rewrite: rewriterRewrite,
      dispose: rewriterDispose,
    }));

    const host = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      loadImagePipeline: load,
      loadPromptRewriter: loadRewriter,
      imageMemory: roomy,
    });
    try {
      const draw = (body: object, path = 'generations') =>
        fetch(`${host.url}/v1/images/${path}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt: 'a cat', ...body }),
        });

      // Request 1: auto-rewrites (PE-T2I installed) and loads both rewriter and diffusion pipeline
      const r1 = await draw({});
      expect(r1.status).toBe(200);
      const j1 = await r1.json();
      expect(j1.revised_prompt).toBe('REWRITTEN: a cat');
      expect(j1.timings.rewrite_ms).toBe(42);
      expect(loadRewriter).toHaveBeenCalledTimes(1);
      expect(load).toHaveBeenCalledTimes(1);
      expect(rewriterDispose).not.toHaveBeenCalled();
      expect(loadedPipelines[0]!.dispose).not.toHaveBeenCalled();
      expect(host.server.registry.images.promptRewriter?.coResident).toBe(true);

      // Request 2: reuses BOTH resident prompt rewriter and resident diffusion pipeline!
      const r2 = await draw({ prompt: 'a dog' });
      expect(r2.status).toBe(200);
      expect((await r2.json()).revised_prompt).toBe('REWRITTEN: a dog');
      expect(loadRewriter).toHaveBeenCalledTimes(1);
      expect(load).toHaveBeenCalledTimes(1);
      expect(rewriterRewrite).toHaveBeenCalledTimes(2);

      // Edit without PE-I2I installed: omitted rewrite_prompt runs raw prompt, explicit true fails with 400
      const editImages = [{ b64_json: Buffer.from('picture').toString('base64') }];
      const editAuto = await draw({ images: editImages }, 'edits');
      expect(editAuto.status).toBe(200);
      expect(await editAuto.json()).not.toHaveProperty('revised_prompt');

      const editForced = await draw({ rewrite_prompt: true, images: editImages }, 'edits');
      expect(editForced.status).toBe(400);
      expect((await editForced.json()).error.code).toBe('prompt_rewriter_unavailable');

      // /v1/images/unload disposes BOTH diffusion pipeline and resident prompt rewriter + calls clearCache()
      coreModuleMocks.clearCache.mockClear();
      const unloaded = await (await fetch(`${host.url}/v1/images/unload`, { method: 'POST' })).json();
      expect(unloaded).toEqual({ unloaded: ['Qwen-Image-2.1'] });
      expect(loadedPipelines[0]!.dispose).toHaveBeenCalledTimes(1);
      expect(rewriterDispose).toHaveBeenCalledTimes(1);
      expect(coreModuleMocks.clearCache).toHaveBeenCalledTimes(1);
      expect(host.server.registry.images.resident).toBeNull();
      expect(host.server.registry.images.promptRewriter).toBeNull();
    } finally {
      await host.close();
    }
  });

  it('runs Stage 0 rewrite and Stage 1-3 diffusion sequentially on tight-memory (16-32 GiB) hosts', async () => {
    const peCreate = 'pe/qwen-image-2.1-pe-t2i-Q4_K_M.gguf';
    const root = await folder([...ALL_FILES, peCreate]);
    const events: string[] = [];

    coreModuleMocks.clearCache.mockImplementation(() => {
      events.push('clearCache');
    });

    const load = vi.fn(async () => {
      events.push('loadPipeline');
      const base = pipeline();
      return {
        generate: async (
          opts: Parameters<ImagePipeline['generate']>[0],
          run: Parameters<ImagePipeline['generate']>[1],
        ) => {
          events.push(`generate:${opts.prompt}`);
          return base.generate(opts, run);
        },
        edit: (opts: Parameters<ImagePipeline['edit']>[0], run: Parameters<ImagePipeline['edit']>[1]) =>
          base.edit(opts, run),
        dispose: async () => {
          events.push('disposePipeline');
        },
      };
    });
    const loadRewriter = vi.fn(async (): Promise<ImagePromptRewriter> => {
      events.push('loadRewriter');
      return {
        task: 'create',
        rewrite: async ({ prompt }) => {
          events.push(`rewrite:${prompt}`);
          return {
            rawPrompt: prompt,
            rewrittenPrompt: `ENHANCED:${prompt}`,
            thinking: '',
            whRatio: '1:1',
            ratioFollow: '',
            parseOk: true,
            durationMs: 55,
          };
        },
        dispose: async () => {
          events.push('disposeRewriter');
        },
      };
    });

    // 24 GiB tight-memory host (offload = true -> non-co-resident)
    const tightMemory = (): ImageMemory => ({
      totalBytes: 24 * GIB,
      activeBytes: 0,
      wiredLimitBytes: 18 * GIB,
      availableBytes: () => 18 * GIB,
    });

    const host = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      loadImagePipeline: load,
      loadPromptRewriter: loadRewriter,
      imageMemory: tightMemory,
    });
    try {
      const draw = (prompt: string, extra: object = {}) =>
        fetch(`${host.url}/v1/images/generations`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt, ...extra }),
        });

      // Request 1: loadRewriter -> rewrite -> disposeRewriter -> clearCache -> loadPipeline -> generate
      const r1 = await draw('first');
      expect(r1.status).toBe(200);
      expect((await r1.json()).revised_prompt).toBe('ENHANCED:first');
      expect(host.server.registry.images.promptRewriter).toBeNull();
      expect(host.server.registry.images.resident).not.toBeNull();

      // Request 2: disposePipeline -> clearCache -> loadRewriter -> rewrite -> disposeRewriter -> clearCache -> loadPipeline -> generate
      const r2 = await draw('second');
      expect(r2.status).toBe(200);
      expect((await r2.json()).revised_prompt).toBe('ENHANCED:second');
      expect(host.server.registry.images.promptRewriter).toBeNull();
      expect(host.server.registry.images.resident).not.toBeNull();

      // Request 3 with rewrite_prompt: false reuses resident pipeline without reloading!
      const r3 = await draw('third', { rewrite_prompt: false });
      expect(r3.status).toBe(200);

      expect(events).toEqual([
        'loadRewriter',
        'rewrite:first',
        'disposeRewriter',
        'clearCache',
        'loadPipeline',
        'generate:ENHANCED:first',
        'disposePipeline',
        'clearCache',
        'loadRewriter',
        'rewrite:second',
        'disposeRewriter',
        'clearCache',
        'loadPipeline',
        'generate:ENHANCED:second',
        'generate:third',
      ]);
    } finally {
      await host.close();
    }
  });

  it('disposes any stale non-co-resident prompt rewriter when resolve() loads diffusion, and wires loadImagePromptRewriter', async () => {
    const peCreate = 'pe/qwen-image-2.1-pe-t2i-Q4_K_M.gguf';
    const root = await folder([...ALL_FILES, peCreate]);
    const entries = await discoverImageModels(root);
    const entry = entries[0]!;

    const disposeRewriter = vi.fn(async () => {});
    const fakeRewriter: ImagePromptRewriter = {
      task: 'create',
      rewrite: vi.fn(),
      dispose: disposeRewriter,
    };
    // Omitted limitBytes omits maxMemoryBytes (never applies a single-model ceiling to process-wide Metal budget).
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(fakeRewriter);
    await expect(loadImagePromptRewriter(entry, 'create')).resolves.toBe(fakeRewriter);
    expect(imageModuleMocks.loadPromptRewriter).toHaveBeenCalledWith({
      task: 'create',
      modelPath: entry.files.promptRewriterCreate,
      maxContextTokens: 32768,
    });
    // High-RAM host limitBytes passes the full process-wide host budget ceiling (not weightBytes + 3.5 GiB!)
    // and forwards explicit cacheDisk quota alongside persistPagedCache and cacheDir.
    const fourGiB = String(4 * GIB);
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(fakeRewriter);
    await expect(
      loadImagePromptRewriter(entry, 'create', {
        weightBytes: 9.5 * GIB,
        limitBytes: 45.9 * GIB,
        cacheDisk: fourGiB,
        persistPagedCache: true,
        cacheDir: '/tmp/pe-cache',
      }),
    ).resolves.toBe(fakeRewriter);
    expect(imageModuleMocks.loadPromptRewriter).toHaveBeenLastCalledWith({
      task: 'create',
      modelPath: entry.files.promptRewriterCreate,
      maxContextTokens: 32768,
      maxMemoryBytes: Math.floor(45.9 * GIB),
      cacheDisk: fourGiB,
      persistPagedCache: true,
      cacheDir: '/tmp/pe-cache',
    });
    // Tight host budget (< 20 GiB, e.g. 24 GiB Mac) passes null maxContextTokens so load_plan sizes dynamically,
    // and omits cacheDir when persistPagedCache is false.
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(fakeRewriter);
    await expect(
      loadImagePromptRewriter(entry, 'create', {
        weightBytes: 9.5 * GIB,
        limitBytes: 15.3 * GIB,
        persistPagedCache: false,
        cacheDir: '/tmp/ignored-when-off',
      }),
    ).resolves.toBe(fakeRewriter);
    expect(imageModuleMocks.loadPromptRewriter).toHaveBeenLastCalledWith({
      task: 'create',
      modelPath: entry.files.promptRewriterCreate,
      maxContextTokens: null,
      maxMemoryBytes: Math.floor(15.3 * GIB),
      persistPagedCache: false,
    });
    // cacheDisk: '0' forces persistPagedCache: false and omits cacheDir while forwarding cacheDisk: '0'.
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(fakeRewriter);
    await expect(
      loadImagePromptRewriter(entry, 'create', {
        limitBytes: 45.9 * GIB,
        cacheDisk: '0',
        persistPagedCache: true,
        cacheDir: '/tmp/ignored-when-cache-disk-zero',
      }),
    ).resolves.toBe(fakeRewriter);
    expect(imageModuleMocks.loadPromptRewriter).toHaveBeenLastCalledWith({
      task: 'create',
      modelPath: entry.files.promptRewriterCreate,
      maxContextTokens: 32768,
      maxMemoryBytes: Math.floor(45.9 * GIB),
      cacheDisk: '0',
      persistPagedCache: false,
    });
    await expect(loadImagePromptRewriter(entry, 'edit')).rejects.toMatchObject({
      code: 'prompt_rewriter_unavailable',
      status: 400,
    });

    // Edit task forwards discovered promptRewriterEditProjector as mmprojPath without a single-model maxMemoryBytes cap.
    const peEdit = 'pe-edit/qwen-image-2.1-pe-i2i-Q4_K_M.gguf';
    const peEditProj = 'pe-edit/mmproj-BF16.gguf';
    const editRoot = await folder([...ALL_FILES, peEdit, peEditProj]);
    const [editEntry] = await discoverImageModels(editRoot);
    expect(editEntry!.files.promptRewriterEdit).toBe(join(editRoot, peEdit));
    expect(editEntry!.files.promptRewriterEditProjector).toBe(join(editRoot, peEditProj));

    const fakeEditRewriter: ImagePromptRewriter = {
      task: 'edit',
      rewrite: vi.fn(),
      dispose: vi.fn(async () => {}),
    };
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(fakeEditRewriter);
    await expect(loadImagePromptRewriter(editEntry!, 'edit')).resolves.toBe(fakeEditRewriter);
    expect(imageModuleMocks.loadPromptRewriter).toHaveBeenLastCalledWith({
      task: 'edit',
      modelPath: editEntry!.files.promptRewriterEdit,
      mmprojPath: editEntry!.files.promptRewriterEditProjector,
      maxContextTokens: 32768,
    });

    // Safetensors directory PE-I2I has no separate projector -> omits mmprojPath.
    const stDirConfig = JSON.stringify({
      architectures: ['Qwen3_5ForConditionalGeneration'],
      model_type: 'qwen3_5',
      vision_config: { hidden_size: 1152 },
    });
    const stEditRoot = await folder([
      ...ALL_FILES,
      ['Qwen-Image-2.1-PE-I2I/config.json', stDirConfig],
      'Qwen-Image-2.1-PE-I2I/model.safetensors',
    ]);
    const [stEditEntry] = await discoverImageModels(stEditRoot);
    expect(stEditEntry!.files.promptRewriterEdit).toBe(join(stEditRoot, 'Qwen-Image-2.1-PE-I2I'));
    expect(stEditEntry!.files.promptRewriterEditProjector).toBeUndefined();
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(fakeEditRewriter);
    await expect(loadImagePromptRewriter(stEditEntry!, 'edit')).resolves.toBe(fakeEditRewriter);
    expect(imageModuleMocks.loadPromptRewriter).toHaveBeenLastCalledWith({
      task: 'edit',
      modelPath: stEditEntry!.files.promptRewriterEdit,
      maxContextTokens: 32768,
    });

    const registry = new ModelRegistry();
    registry.images.setPromptRewriter({
      model: 'Qwen-Image-2.1',
      task: 'create',
      rewriter: fakeRewriter,
      coResident: false,
    });
    const cap = imageCapability({
      entries: () => entries,
      registry,
      load: async () => pipeline(),
      releaseChat: async () => {},
      memory: roomy,
    });
    await cap.resolve('Qwen-Image-2.1', 'fine');
    expect(disposeRewriter).toHaveBeenCalledTimes(1);
    expect(registry.images.promptRewriter).toBeNull();
  });

  it('fails fast before loading or evicting diffusion when rewriter needBytes exceeds host limit, and reloads when mmprojPath changes', async () => {
    const peEdit = 'pe-edit/qwen-image-2.1-pe-i2i-Q8_0.gguf';
    const peEditProjA = 'pe-edit/mmproj-A-BF16.gguf';
    const peEditProjB = 'pe-edit/mmproj-B-BF16.gguf';
    const root = await folder([...ALL_FILES, peEdit, peEditProjA]);
    let entries = await discoverImageModels(root);
    const peEditFull = join(root, peEdit);

    // 1. 16 GiB Mac with 9.5 GiB Q8_0 PE: needBytes (12.5 GiB) > limit (10.2 GiB) -> fails fast with 503 out_of_memory
    //    WITHOUT calling loadPromptRewriter or disposing an already-resident diffusion pipeline.
    fsProbeHook.statSize = (target) => (target === peEditFull ? 9.5 * GIB : null);
    const residentPipe = pipeline();
    const registry16 = new ModelRegistry();
    registry16.images.set({
      name: 'Qwen-Image-2.1',
      tasks: ['create', 'edit'],
      speed: 'fine',
      pipeline: residentPipe,
    });
    const loadRewriter16 = vi.fn(async () => ({
      task: 'edit' as const,
      rewrite: vi.fn(),
      dispose: vi.fn(async () => {}),
    }));
    const releaseChat16 = vi.fn(async () => {});
    const cap16 = imageCapability({
      entries: () => entries,
      registry: registry16,
      load: async () => pipeline(),
      loadPromptRewriter: loadRewriter16,
      releaseChat: releaseChat16,
      memory: () => ({
        totalBytes: 16 * GIB,
        activeBytes: 0,
        wiredLimitBytes: 0,
        availableBytes: () => 12 * GIB,
      }),
    });
    await expect(cap16.resolvePromptRewriter('Qwen-Image-2.1', 'edit')).rejects.toMatchObject({
      code: 'out_of_memory',
      status: 503,
    });
    expect(loadRewriter16).not.toHaveBeenCalled();
    expect(releaseChat16).not.toHaveBeenCalled();
    expect(residentPipe.dispose).not.toHaveBeenCalled();
    expect(registry16.images.resident).not.toBeNull();

    // 2. Roomy host: stores both path and mmprojPath, fast-returns on exact match, reloads when mmprojPath changes.
    fsProbeHook.statSize = null;
    const registryRoomy = new ModelRegistry();
    const disposals: ReturnType<typeof vi.fn>[] = [];
    const loadRewriterRoomy = vi.fn(async (): Promise<ImagePromptRewriter> => {
      const dispose = vi.fn(async () => {});
      disposals.push(dispose);
      return { task: 'edit', rewrite: vi.fn(), dispose };
    });
    const capRoomy = imageCapability({
      entries: () => entries,
      registry: registryRoomy,
      load: async () => pipeline(),
      loadPromptRewriter: loadRewriterRoomy,
      releaseChat: async () => {},
      memory: roomy,
    });

    await capRoomy.resolvePromptRewriter('Qwen-Image-2.1', 'edit');
    expect(loadRewriterRoomy).toHaveBeenCalledTimes(1);
    expect(registryRoomy.images.promptRewriter).toMatchObject({
      model: 'Qwen-Image-2.1',
      task: 'edit',
      path: peEditFull,
      mmprojPath: join(root, peEditProjA),
      coResident: true,
    });

    // Exact same path + mmprojPath -> fast-return without reloading
    await capRoomy.resolvePromptRewriter('Qwen-Image-2.1', 'edit');
    expect(loadRewriterRoomy).toHaveBeenCalledTimes(1);
    expect(disposals[0]).not.toHaveBeenCalled();

    // Swap mmproj on disk (same modelPath, different mmprojPath) -> disposes old & reloads!
    await rm(join(root, peEditProjA));
    await writeFile(join(root, peEditProjB), VALID_MMPROJ_GGUF);
    entries = await discoverImageModels(root);
    await capRoomy.resolvePromptRewriter('Qwen-Image-2.1', 'edit');
    expect(disposals[0]).toHaveBeenCalledTimes(1);
    expect(loadRewriterRoomy).toHaveBeenCalledTimes(2);
    expect(registryRoomy.images.promptRewriter?.mmprojPath).toBe(join(root, peEditProjB));
  });

  it('keeps both PE-T2I and PE-I2I co-resident on 64+ GiB hosts, evicts only the other slot on 48 GiB hosts, and forwards persistPagedCache/cacheDir', async () => {
    const peCreate = 'pe/qwen-image-2.1-pe-t2i-Q8_0.gguf';
    const peEdit = 'pe-edit/qwen-image-2.1-pe-i2i-Q8_0.gguf';
    const peEditProj = 'pe-edit/mmproj-BF16.gguf';
    const root = await folder([...ALL_FILES, peCreate, peEdit, peEditProj]);
    const entries = await discoverImageModels(root);
    const entry = entries[0]!;

    // 1. 64 GiB host: pipeline (18 GiB) + PE-T2I (8 GiB) + PE-I2I (9 GiB) + 4 GiB = 39 GiB <= 45.9 GiB -> dual-slot co-resident!
    fsProbeHook.statSize = (target) => {
      if (target === entry.files.transformer) return 10 * GIB;
      if (target === entry.files.textEncoder) return 6.5 * GIB;
      if (target === entry.files.visionProjector) return 1.2 * GIB;
      if (target === entry.files.vae) return 0.3 * GIB;
      if (target === entry.files.promptRewriterCreate) return 8 * GIB;
      if (target === entry.files.promptRewriterEdit) return 8 * GIB;
      if (target === entry.files.promptRewriterEditProjector) return 1 * GIB;
      return null;
    };

    const loadPipe64 = vi.fn(async () => pipeline());
    const createDispose64 = vi.fn(async () => {});
    const editDispose64 = vi.fn(async () => {});
    const fourGiB = String(4 * GIB);
    const receivedOpts: {
      task: string;
      limitBytes?: number;
      cacheDisk?: string;
      persistPagedCache?: boolean;
      cacheDir?: string;
    }[] = [];
    const loadRewriter64 = vi.fn(async (_entry, task, opts): Promise<ImagePromptRewriter> => {
      receivedOpts.push({
        task,
        limitBytes: opts?.limitBytes,
        cacheDisk: opts?.cacheDisk,
        persistPagedCache: opts?.persistPagedCache,
        cacheDir: opts?.cacheDir,
      });
      return {
        task,
        rewrite: vi.fn(async ({ prompt }) => ({
          rawPrompt: prompt,
          rewrittenPrompt: `${task}:${prompt}`,
          thinking: '',
          whRatio: '1:1',
          ratioFollow: '',
          parseOk: true,
          durationMs: 12,
        })),
        dispose: task === 'create' ? createDispose64 : editDispose64,
      };
    });

    const host64 = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      cacheDisk: fourGiB,
      persistPagedCache: { flag: true, byDefault: true },
      cacheDir: '/tmp/custom-pe-cache',
      loadImagePipeline: loadPipe64,
      loadPromptRewriter: loadRewriter64,
      imageMemory: () => ({
        totalBytes: 64 * GIB,
        activeBytes: 0,
        wiredLimitBytes: 54 * GIB,
        availableBytes: () => 50 * GIB,
      }),
    });
    try {
      const postImg = (path: string, body: object) =>
        fetch(`${host64.url}/v1/images/${path}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt: 'a mountain', ...body }),
        });

      coreModuleMocks.clearCache.mockClear();
      expect((await postImg('generations', {})).status).toBe(200);
      expect((await postImg('edits', { images: [{ b64_json: Buffer.from('pic').toString('base64') }] })).status).toBe(
        200,
      );
      expect((await postImg('generations', { prompt: 'again' })).status).toBe(200);

      // Both rewriters and the pipeline stayed warm: zero disposals, zero clearCache calls!
      expect(loadRewriter64).toHaveBeenCalledTimes(2);
      expect(loadPipe64).toHaveBeenCalledTimes(1);
      expect(createDispose64).not.toHaveBeenCalled();
      expect(editDispose64).not.toHaveBeenCalled();
      expect(coreModuleMocks.clearCache).not.toHaveBeenCalled();
      expect(host64.server.registry.images.promptRewriters).toHaveLength(2);
      expect(receivedOpts).toEqual([
        {
          task: 'create',
          limitBytes: 54 * GIB * 0.85,
          cacheDisk: fourGiB,
          persistPagedCache: true,
          cacheDir: '/tmp/custom-pe-cache',
        },
        {
          task: 'edit',
          limitBytes: 54 * GIB * 0.85,
          cacheDisk: fourGiB,
          persistPagedCache: true,
          cacheDir: '/tmp/custom-pe-cache',
        },
      ]);
    } finally {
      await host64.close();
    }

    // 2. 48 GiB host (limit = 30.6 GiB) with realistic catalog sizes (14.25 GiB pipeline, 8.87 GiB PE-T2I,
    //    9.73 GiB PE-I2I): 1 rewriter + pipeline fits (14.25 + 8.87 + 1.5 + 4 = 28.62 <= 30.6; edit: 29.48 <= 30.6),
    //    but 2 rewriters do not (14.25 + 8.87 + 9.73 + 3.0 + 4.0 = 39.85 > 30.6). Switching create -> edit evicts
    //    ONLY the create rewriter and keeps the diffusion pipeline warm!
    fsProbeHook.statSize = (target) => {
      if (target === entry.files.transformer) return 7.5 * GIB;
      if (target === entry.files.textEncoder) return 5.0 * GIB;
      if (target === entry.files.visionProjector) return 1.1 * GIB;
      if (target === entry.files.vae) return 0.65 * GIB;
      if (target === entry.files.promptRewriterCreate) return 8.87 * GIB;
      if (target === entry.files.promptRewriterEdit) return 8.73 * GIB;
      if (target === entry.files.promptRewriterEditProjector) return 1.0 * GIB;
      return null;
    };
    const registry48 = new ModelRegistry();
    const pipe48 = pipeline();
    const createDispose48 = vi.fn(async () => {});
    const editDispose48 = vi.fn(async () => {});
    const cap48 = imageCapability({
      entries: () => entries,
      registry: registry48,
      load: async () => pipe48,
      loadPromptRewriter: async (_entry, task) => ({
        task,
        rewrite: vi.fn(),
        dispose: task === 'create' ? createDispose48 : editDispose48,
      }),
      releaseChat: async () => {},
      memory: () => ({
        totalBytes: 48 * GIB,
        activeBytes: 0,
        wiredLimitBytes: 36 * GIB,
        availableBytes: () => 36 * GIB,
      }),
    });

    await cap48.resolve('Qwen-Image-2.1', 'fine');
    await cap48.resolvePromptRewriter('Qwen-Image-2.1', 'create');
    expect(registry48.images.resident).not.toBeNull();
    expect(registry48.images.holdsPromptRewriter('Qwen-Image-2.1', 'create')).toBe(true);
    expect(pipe48.dispose).not.toHaveBeenCalled();

    // Switching to edit evicts ONLY the create slot and keeps the diffusion pipeline warm.
    await cap48.resolvePromptRewriter('Qwen-Image-2.1', 'edit');
    expect(createDispose48).toHaveBeenCalledTimes(1);
    expect(pipe48.dispose).not.toHaveBeenCalled();
    expect(registry48.images.resident).not.toBeNull();
    expect(registry48.images.holdsPromptRewriter('Qwen-Image-2.1', 'create')).toBe(false);
    expect(registry48.images.holdsPromptRewriter('Qwen-Image-2.1', 'edit')).toBe(true);
  });

  it('evicts LRU prompt rewriters on warm diffusion when post-rewrite memory headroom drops, while keeping diffusion warm', async () => {
    const peCreate = 'pe/qwen-image-2.1-pe-t2i-Q8_0.gguf';
    const peEdit = 'pe-edit/qwen-image-2.1-pe-i2i-Q8_0.gguf';
    const peEditProj = 'pe-edit/mmproj-BF16.gguf';
    const root = await folder([...ALL_FILES, peCreate, peEdit, peEditProj]);
    const entries = await discoverImageModels(root);
    const entry = entries[0]!;
    fsProbeHook.statSize = (target) => {
      if (target === entry.files.transformer) return 7.5 * GIB;
      if (target === entry.files.textEncoder) return 5.0 * GIB;
      if (target === entry.files.visionProjector) return 1.1 * GIB;
      if (target === entry.files.vae) return 0.65 * GIB;
      if (target === entry.files.promptRewriterCreate) return 8.87 * GIB;
      if (target === entry.files.promptRewriterEdit) return 8.73 * GIB;
      if (target === entry.files.promptRewriterEditProjector) return 1.0 * GIB;
      return null;
    };

    // 64 GiB host (wiredLimit 48 GiB -> limit 40.8 GiB): both PE-T2I and PE-I2I fit initially.
    let activeBytes = 0;
    let availableBytes = 40 * GIB;
    const pipe = pipeline();
    const loadPipe = vi.fn(async () => {
      activeBytes += 14.25 * GIB;
      return pipe;
    });
    const createDispose = vi.fn(async () => {
      activeBytes = Math.max(14.25 * GIB, activeBytes - 10.37 * GIB);
    });
    const editDispose = vi.fn(async () => {
      activeBytes = Math.max(14.25 * GIB, activeBytes - 12 * GIB);
    });
    let editRewriteCount = 0;
    const loadRewriter = vi.fn(async (_entry, task): Promise<ImagePromptRewriter> => {
      activeBytes += task === 'create' ? 10.37 * GIB : 11.23 * GIB;
      return {
        task,
        rewrite: vi.fn(async ({ prompt }) => {
          // On the 2nd edit rewrite, simulate retained KV/GDN/vision cache growing past safe diffusion headroom.
          if (task === 'edit') {
            editRewriteCount += 1;
            if (editRewriteCount === 2) {
              activeBytes = 38.5 * GIB; // 38.5 + 4.0 = 42.5 > 40.8 limit!
            }
          }
          return {
            rawPrompt: prompt,
            rewrittenPrompt: `${task}:${prompt}`,
            thinking: '',
            whRatio: '1:1',
            ratioFollow: '',
            parseOk: true,
            durationMs: 10,
          };
        }),
        dispose: task === 'create' ? createDispose : editDispose,
      };
    });

    const host = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      loadImagePipeline: loadPipe,
      loadPromptRewriter: loadRewriter,
      imageMemory: () => ({
        totalBytes: 64 * GIB,
        activeBytes,
        wiredLimitBytes: 48 * GIB,
        availableBytes: () => availableBytes,
      }),
    });
    try {
      const postImg = (path: string, body: object) =>
        fetch(`${host.url}/v1/images/${path}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt: 'a river', ...body }),
        });
      const editImages = [{ b64_json: Buffer.from('pic').toString('base64') }];
      const releaseSpy = vi.spyOn(host.server.modelWork, 'withWeightRelease');

      // 1. Create + Edit both load and stay co-resident; healthy headroom -> ZERO withWeightRelease calls!
      expect((await postImg('generations', {})).status).toBe(200);
      expect((await postImg('edits', { images: editImages })).status).toBe(200);
      expect(releaseSpy).not.toHaveBeenCalled();
      expect(createDispose).not.toHaveBeenCalled();
      expect(editDispose).not.toHaveBeenCalled();
      expect(host.server.registry.images.promptRewriters.map((r) => r.task)).toEqual(['create', 'edit']);

      // 2. Second edit rewrite grows activeBytes past 40.8 - 4.0 = 36.8 GiB.
      //    Warm diffusion recheck acquires withWeightRelease, evicts LRU 'create' slot (freeing ~10.37 GiB -> 28.13 GiB),
      //    keeps active 'edit' rewriter AND warm diffusion pipeline intact!
      expect((await postImg('edits', { prompt: 'turn into sunset', images: editImages })).status).toBe(200);
      expect(releaseSpy).toHaveBeenCalledTimes(1);
      expect(createDispose).toHaveBeenCalledTimes(1);
      expect(editDispose).not.toHaveBeenCalled();
      expect(pipe.dispose).not.toHaveBeenCalled();
      expect(loadPipe).toHaveBeenCalledTimes(1);
      expect(host.server.registry.images.promptRewriters.map((r) => r.task)).toEqual(['edit']);

      // 3. When only availableBytes drops below 2.4 GiB (while activeBytes is healthy), reclaim trims MLX cache first
      //    and preserves the remaining 'edit' rewriter if clearCache() restores available memory!
      releaseSpy.mockClear();
      coreModuleMocks.clearCache.mockReset();
      availableBytes = 1.5 * GIB;
      coreModuleMocks.clearCache.mockImplementationOnce(() => {
        availableBytes = 12 * GIB;
      });
      expect((await postImg('edits', { prompt: 'add clouds', images: editImages })).status).toBe(200);
      expect(releaseSpy).toHaveBeenCalledTimes(1);
      expect(coreModuleMocks.clearCache).toHaveBeenCalledTimes(1);
      expect(editDispose).not.toHaveBeenCalled();
      expect(pipe.dispose).not.toHaveBeenCalled();
      expect(host.server.registry.images.promptRewriters.map((r) => r.task)).toEqual(['edit']);

      // 4. When clearCache() does NOT restore availableBytes above 2.4 GiB, reclaim evicts the remaining 'edit'
      //    rewriter while still preserving the warm diffusion pipeline!
      releaseSpy.mockClear();
      coreModuleMocks.clearCache.mockReset();
      availableBytes = 1.5 * GIB;
      editDispose.mockImplementationOnce(async () => {
        activeBytes = Math.max(14.25 * GIB, activeBytes - 12 * GIB);
        availableBytes = 14 * GIB;
      });
      expect((await postImg('edits', { prompt: 'add rain', images: editImages })).status).toBe(200);
      expect(releaseSpy).toHaveBeenCalledTimes(1);
      expect(editDispose).toHaveBeenCalledTimes(1);
      expect(pipe.dispose).not.toHaveBeenCalled();
      expect(loadPipe).toHaveBeenCalledTimes(1);
      expect(host.server.registry.images.promptRewriters).toHaveLength(0);
      expect(host.server.registry.images.resident).not.toBeNull();
    } finally {
      await host.close();
    }
  });

  it('forwards cacheDisk: "0" and explicit cacheDisk quota end-to-end from host through imageCapability and loadImagePromptRewriter', async () => {
    const peCreate = 'pe/qwen-image-2.1-pe-t2i-Q4_K_M.gguf';
    const root = await folder([...ALL_FILES, peCreate]);
    const entries = await discoverImageModels(root);
    const entry = entries[0]!;
    const makeFakeRewriter = (): ImagePromptRewriter => ({
      task: 'create',
      rewrite: vi.fn(async ({ prompt }) => ({
        rawPrompt: prompt,
        rewrittenPrompt: `REWRITTEN:${prompt}`,
        thinking: '',
        whRatio: '1:1',
        ratioFollow: '',
        parseOk: true,
        durationMs: 5,
      })),
      dispose: vi.fn(async () => {}),
    });

    // 1. Host with cacheDisk: '0' (even with persistPagedCache enabled for other families):
    //    default loadImagePromptRewriter forwards cacheDisk: '0', persistPagedCache: false, and no cacheDir.
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(makeFakeRewriter());
    const hostOff = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      cacheDisk: '0',
      persistPagedCache: { flag: true, byDefault: true },
      loadImagePipeline: async () => pipeline(),
      imageMemory: roomy,
    });
    try {
      const res = await fetch(`${hostOff.url}/v1/images/generations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt: 'a fox' }),
      });
      expect(res.status).toBe(200);
      expect(imageModuleMocks.loadPromptRewriter).toHaveBeenCalledTimes(1);
      expect(imageModuleMocks.loadPromptRewriter).toHaveBeenCalledWith({
        task: 'create',
        modelPath: entry.files.promptRewriterCreate,
        maxContextTokens: 32768,
        maxMemoryBytes: Math.floor(110 * GIB * 0.85),
        cacheDisk: '0',
        persistPagedCache: false,
      });
    } finally {
      await hostOff.close();
    }

    // 2. Host with explicit cacheDisk quota + persistPagedCache + cacheDir:
    //    default loadImagePromptRewriter forwards all three to @mlx-node/image loadPromptRewriter.
    const fourGiB = String(4 * GIB);
    imageModuleMocks.loadPromptRewriter.mockReset();
    imageModuleMocks.loadPromptRewriter.mockResolvedValueOnce(makeFakeRewriter());
    const hostQuota = await createInferenceHost({
      modelsDir: root,
      port: 0,
      disableStore: true,
      cacheDisk: fourGiB,
      persistPagedCache: { flag: true, byDefault: true },
      cacheDir: '/tmp/quota-pe-cache',
      loadImagePipeline: async () => pipeline(),
      imageMemory: roomy,
    });
    try {
      const res = await fetch(`${hostQuota.url}/v1/images/generations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: 'Qwen-Image-2.1', prompt: 'a wolf' }),
      });
      expect(res.status).toBe(200);
      expect(imageModuleMocks.loadPromptRewriter).toHaveBeenCalledTimes(1);
      expect(imageModuleMocks.loadPromptRewriter).toHaveBeenCalledWith({
        task: 'create',
        modelPath: entry.files.promptRewriterCreate,
        maxContextTokens: 32768,
        maxMemoryBytes: Math.floor(110 * GIB * 0.85),
        cacheDisk: fourGiB,
        persistPagedCache: true,
        cacheDir: '/tmp/quota-pe-cache',
      });
    } finally {
      await hostQuota.close();
    }

    // 3. Direct imageCapability({ cacheDisk: '0', persistPagedCache: true, cacheDir }) also coerces
    //    persistPagedCache to false and strips cacheDir before invoking loadPromptRewriter.
    const directLoad = vi.fn(async () => makeFakeRewriter());
    const directRegistry = new ModelRegistry();
    const directCap = imageCapability({
      entries: () => entries,
      registry: directRegistry,
      load: async () => pipeline(),
      loadPromptRewriter: directLoad,
      releaseChat: async () => {},
      memory: roomy,
      cacheDisk: '0',
      persistPagedCache: true,
      cacheDir: '/tmp/ignored-cache-dir',
    });
    await directCap.resolvePromptRewriter('Qwen-Image-2.1', 'create');
    expect(directLoad).toHaveBeenCalledTimes(1);
    expect(directLoad).toHaveBeenCalledWith(entry, 'create', {
      weightBytes: expect.any(Number),
      limitBytes: 110 * GIB * 0.85,
      cacheDisk: '0',
      persistPagedCache: false,
    });
  });
});
