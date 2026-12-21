import { readdir, stat } from 'node:fs/promises';
import { totalmem } from 'node:os';
import { join } from 'node:path';

import * as core from '@mlx-node/core';
import { hostRuntimeStats, memoryStats, type RuntimeCapabilities } from '@mlx-node/core';
import {
  fileIdentityStamp,
  hasPromptRewriter as hasPromptRewriterFiles,
  IMAGE_MIN_MEMORY_GB,
  vaeConfigPath,
  type DiscoveredImageModel,
  type ImageFileRole,
  type ImageSpeed,
  type ImageTask,
} from '@mlx-node/image/catalog';

import { resolveClearCache } from '../idle-sweeper.js';
import { imageModelEntry, type ImagePipeline, type ImagePromptRewriter } from '../image-registry.js';
import { ImageError } from '../image-service.js';
import type { ModelRegistry } from '../registry.js';
import { isMemoryRefusal } from '../weight-residency.js';
import type { CapabilityAdapter } from './capability-models.js';

const GIB = 1024 ** 3;
/** Below this much memory the pipeline keeps one stage loaded at a time. */
const WHOLE_PIPELINE_MIN_BYTES = 32 * GIB;
/** What a run needs beside the weights: latents, attention buffers and the VAE's decode. */
const WORKING_BYTES = 4 * GIB;
/** Working memory (dequantized Q8_0 embeddings + reserves + capped KV pool + GDN states) beside rewriter weights. */
const REWRITER_WORKING_BYTES = 3 * GIB;
/** Bounded overhead above rewriter weights passed as `maxMemoryBytes` to `Qwen35Model.load`. */
const REWRITER_MAX_MEMORY_OVERHEAD_BYTES = Math.round(3.5 * GIB);
/** Context window cap passed to `Qwen35Model.load` for prompt rewriters. */
const REWRITER_MAX_CONTEXT_TOKENS = 32768;
/** Part of the memory MLX may wire that a chat model and an image model may fill together. */
const SHARED_FILL = 0.85;
/** Part of dedicated discrete GPU VRAM that a chat model and an image model may fill together. */
const DISCRETE_SHARED_FILL = 0.9;
/** Part of the need that must be free. macOS takes the rest from other apps' idle pages. */
const MIN_AVAILABLE_PART = 0.6;

export interface ImageMemory {
  /** Physical memory of this machine. */
  totalBytes: number;
  /** Bytes MLX holds now. */
  activeBytes: number;
  /** Reclaimable bytes held in MLX's caching allocator pool (discrete CUDA). */
  cacheBytes?: number;
  /** Most bytes MLX may wire; 0 when unknown. */
  wiredLimitBytes: number;
  /** Whether `totalBytes` is shared with the host OS (unified memory). Defaults to `true` when omitted. */
  unifiedMemory?: boolean;
  /** Memory the host can give now; undefined when unknown. */
  availableBytes: () => number | undefined;
  /** Trims MLX's caching allocator pool back to the device so `availableBytes()` reflects reclaimed VRAM. */
  clearCache?: () => void;
}

export interface ImageLoadPlan {
  /** Load the text encoder, the transformer and the VAE one after the other. */
  offload: boolean;
  needBytes: number;
  /** The chat models must leave first. */
  releaseChat: boolean;
}

const positiveBytes = (value: number | undefined): number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0;

const sharedLimit = (memory: Pick<ImageMemory, 'totalBytes' | 'wiredLimitBytes' | 'unifiedMemory'>): number => {
  if (memory.unifiedMemory === false) {
    // Dedicated discrete VRAM is not shared with the host OS, so do not apply Apple Metal's
    // 75% unified-RAM wired-memory fallback.
    const cap = memory.wiredLimitBytes > 0 ? Math.min(memory.wiredLimitBytes, memory.totalBytes) : memory.totalBytes;
    return cap * DISCRETE_SHARED_FILL;
  }
  return (memory.wiredLimitBytes || memory.totalBytes * 0.75) * SHARED_FILL;
};

export function planImageLoad(sizes: Partial<Record<ImageFileRole, number>>, memory: ImageMemory): ImageLoadPlan {
  const entries = Object.entries(sizes) as [ImageFileRole, number][];
  const of = (...roles: ImageFileRole[]): number =>
    entries.reduce((sum, [role, bytes]) => (roles.includes(role) ? sum + bytes : sum), 0);
  const encoder = of('textEncoder', 'visionProjector');
  const transformer = of('transformer');
  const vae = of('vae');
  const offload = memory.totalBytes < WHOLE_PIPELINE_MIN_BYTES;
  // Sequential offload retains the VAE alongside the encoder (during edits) and alongside the
  // transformer (during previewed denoising), so budget the VAE together with the largest stage.
  const needBytes = (offload ? Math.max(encoder, transformer) + vae : encoder + transformer + vae) + WORKING_BYTES;
  const limit = sharedLimit(memory);
  const available = memory.availableBytes();
  const reclaimableCache = positiveBytes(memory.cacheBytes);
  const effectiveAvailable =
    available === undefined ? undefined : Math.min(memory.totalBytes, available + reclaimableCache);
  return {
    offload,
    needBytes,
    releaseChat:
      memory.activeBytes + needBytes > limit || (effectiveAvailable !== undefined && effectiveAvailable < needBytes),
  };
}

export interface PromptRewriterLoadPlan {
  /** Whether the prompt rewriter fits within the host's memory budget at all. */
  fits: boolean;
  /** Whether the prompt rewriter may stay resident alongside the diffusion pipeline. */
  coResident: boolean;
  /** Estimated memory needed to load and run the prompt rewriter. */
  needBytes: number;
  /** Whether a resident diffusion pipeline must be disposed before loading the rewriter. */
  disposePipeline: boolean;
  /** Whether chat models must be released before loading the rewriter. */
  releaseChat: boolean;
}

export function planPromptRewriterLoad(
  rewriterWeightBytes: number,
  imageSizes: Partial<Record<ImageFileRole, number>>,
  memory: ImageMemory,
): PromptRewriterLoadPlan {
  const imagePlan = planImageLoad(imageSizes, memory);
  const needBytes = rewriterWeightBytes + REWRITER_WORKING_BYTES;
  const limit = sharedLimit(memory);
  const fits = needBytes <= limit;
  const coResident = fits && !imagePlan.offload && needBytes + imagePlan.needBytes <= limit;
  const available = memory.availableBytes();
  const reclaimableCache = positiveBytes(memory.cacheBytes);
  const effectiveAvailable =
    available === undefined ? undefined : Math.min(memory.totalBytes, available + reclaimableCache);
  return {
    fits,
    coResident,
    needBytes,
    disposePipeline: !coResident,
    releaseChat:
      memory.activeBytes + needBytes > limit || (effectiveAvailable !== undefined && effectiveAvailable < needBytes),
  };
}

function safeRuntimeCapabilities(): Partial<RuntimeCapabilities> | null {
  try {
    const read = (core as { getRuntimeCapabilities?: () => Partial<RuntimeCapabilities> }).getRuntimeCapabilities;
    if (typeof read !== 'function') return null;
    const caps = read();
    return caps && typeof caps === 'object' ? caps : null;
  } catch {
    return null;
  }
}

function safeFreeDeviceMemory(): number | undefined {
  try {
    const read = (core as { queryFreeDeviceMemoryBytes?: () => number | null }).queryFreeDeviceMemoryBytes;
    if (typeof read !== 'function') return undefined;
    const bytes = read();
    return typeof bytes === 'number' && Number.isFinite(bytes) && bytes >= 0 ? bytes : undefined;
  } catch {
    return undefined;
  }
}

export const machineMemory = (): ImageMemory => {
  const { active, cache, wiredLimit } = memoryStats();
  const caps = safeRuntimeCapabilities();
  const discreteCuda =
    caps?.backend === 'cuda' &&
    !caps.isUnifiedMemory &&
    typeof caps.totalMemoryBytes === 'number' &&
    Number.isFinite(caps.totalMemoryBytes) &&
    caps.totalMemoryBytes > 0;
  if (discreteCuda) {
    const totalBytes = caps.totalMemoryBytes!;
    return {
      totalBytes,
      activeBytes: active,
      cacheBytes: positiveBytes(cache),
      wiredLimitBytes: wiredLimit > 0 && wiredLimit <= totalBytes ? wiredLimit : 0,
      unifiedMemory: false,
      availableBytes: safeFreeDeviceMemory,
      clearCache: () => resolveClearCache()(),
    };
  }
  return {
    totalBytes: totalmem(),
    activeBytes: active,
    wiredLimitBytes: wiredLimit,
    unifiedMemory: true,
    availableBytes: () => hostRuntimeStats()?.hostAvailableBytes,
  };
};

const isAbsent = (error: unknown): boolean => {
  const code = (error as NodeJS.ErrnoException).code;
  return code === 'ENOENT' || code === 'ENOTDIR';
};

const isMemoryFailure = (error: unknown): boolean => {
  const text = (error instanceof Error ? error.message : String(error)).toLowerCase();
  return text.includes('insufficient memory') || text.includes('outofmemory') || isMemoryRefusal(error);
};

/** Whether a native pipeline load error is specific to the optional vision projector (`mmproj`). */
function isVisionProjectorLoadError(error: unknown, mmprojPath: string): boolean {
  if (isMemoryFailure(error)) return false;
  const text = (error instanceof Error ? error.message : String(error)).toLowerCase();
  const fullPath = mmprojPath.toLowerCase();
  return (
    text.includes('mmproj') ||
    text.includes('vision projector') ||
    text.includes('clip.vision') ||
    text.includes('clip projector') ||
    ((fullPath.includes('/') || fullPath.includes('\\')) && text.includes(fullPath)) ||
    text.includes('v.patch_embd') ||
    text.includes('v.position_embd') ||
    text.includes('v.post_ln') ||
    text.includes('v.deepstack') ||
    text.includes('v.blk.')
  );
}

const DIFFUSION_SIZE_ROLES = new Set<ImageFileRole>(['transformer', 'textEncoder', 'visionProjector', 'vae']);

const fileSizes = async (entry: DiscoveredImageModel): Promise<Partial<Record<ImageFileRole, number>>> => {
  const sizes: Partial<Record<ImageFileRole, number>> = {};
  const roles = (Object.entries(entry.files) as [ImageFileRole, string][]).filter(([role]) =>
    DIFFUSION_SIZE_ROLES.has(role),
  );
  await Promise.all(
    roles.map(async ([role, path]) => {
      try {
        sizes[role] = (await stat(path)).size;
      } catch (error) {
        if (role === 'visionProjector' && isAbsent(error)) return;
        throw error;
      }
    }),
  );
  return sizes;
};

async function pathWeightBytes(path: string): Promise<number> {
  const info = await stat(path);
  if (!info.isDirectory()) return info.size;
  const entries = await readdir(path, { withFileTypes: true });
  const weightFiles = entries.filter(
    (item) =>
      item.isFile() && (item.name.toLowerCase().endsWith('.safetensors') || item.name.toLowerCase().endsWith('.gguf')),
  );
  const targets = weightFiles.length > 0 ? weightFiles : entries.filter((item) => item.isFile());
  const sizes = await Promise.all(targets.map(async (item) => (await stat(join(path, item.name))).size));
  return sizes.reduce((sum, bytes) => sum + bytes, 0);
}

async function rewriterFileBytes(entry: DiscoveredImageModel, task: ImageTask): Promise<number> {
  if (task === 'create') {
    const modelPath = entry.files.promptRewriterCreate;
    if (modelPath === undefined) return 0;
    return pathWeightBytes(modelPath);
  }
  const modelPath = entry.files.promptRewriterEdit;
  if (modelPath === undefined) return 0;
  const baseBytes = await pathWeightBytes(modelPath);
  const projectorPath = entry.files.promptRewriterEditProjector;
  if (projectorPath === undefined) return baseBytes;
  try {
    return baseBytes + (await stat(projectorPath)).size;
  } catch (error) {
    if (isAbsent(error)) return baseBytes;
    throw error;
  }
}

export interface LoadImagePromptRewriterOptions {
  /** Optional host memory ceiling in bytes to cap `maxMemoryBytes`. */
  limitBytes?: number;
  /** Optional precomputed weight size in bytes (avoids redundant filesystem stat calls). */
  weightBytes?: number;
}

/** Loads the Qwen-Image-2.1 prompt rewriter (`PE-T2I` or `PE-I2I`) for `entry` and `task`. */
export async function loadImagePromptRewriter(
  entry: DiscoveredImageModel,
  task: ImageTask,
  options?: LoadImagePromptRewriterOptions,
): Promise<ImagePromptRewriter> {
  if (!hasPromptRewriterFiles(task, entry.files)) {
    throw new ImageError(
      'prompt_rewriter_unavailable',
      'Prompt rewriter weights are not installed for this task.',
      400,
    );
  }
  const modelPath = task === 'create' ? entry.files.promptRewriterCreate! : entry.files.promptRewriterEdit!;
  const mmprojPath = task === 'edit' ? entry.files.promptRewriterEditProjector : undefined;
  const rewriterWeightBytes = options?.weightBytes ?? (await rewriterFileBytes(entry, task));
  const targetMaxMemory = rewriterWeightBytes + REWRITER_MAX_MEMORY_OVERHEAD_BYTES;
  const maxMemoryBytes =
    options?.limitBytes !== undefined && Number.isFinite(options.limitBytes) && options.limitBytes > 0
      ? Math.min(targetMaxMemory, Math.floor(options.limitBytes))
      : targetMaxMemory;
  const { loadPromptRewriter } = await import('@mlx-node/image');
  return loadPromptRewriter({
    task,
    modelPath,
    ...(mmprojPath !== undefined ? { mmprojPath } : {}),
    maxContextTokens: REWRITER_MAX_CONTEXT_TOKENS,
    maxMemoryBytes,
  });
}

const projectorStamp = (path: string | undefined): Promise<string | undefined> => fileIdentityStamp(path);

/** Loads the native pipeline of `entry`. Falls back to create-only if the optional vision projector fails to load. */
export async function loadImagePipeline(
  entry: DiscoveredImageModel,
  _speed: ImageSpeed,
  offload: boolean,
): Promise<ImagePipeline> {
  const { files } = entry;
  if (
    files.transformer === undefined ||
    files.textEncoder === undefined ||
    files.vae === undefined ||
    files.tokenizer === undefined
  )
    throw new Error(`${entry.name} is not complete`);
  const { editImages, generateImage, loadQwenImage } = await import('@mlx-node/image');
  const baseOptions = {
    transformerPath: files.transformer,
    textEncoderPath: files.textEncoder,
    vaePath: files.vae,
    vaeConfigPath: vaeConfigPath(files.vae),
    tokenizerDir: files.tokenizer,
    offload,
  };
  let model;
  let createOnlyFallback = false;
  if (files.visionProjector !== undefined) {
    try {
      model = await loadQwenImage({ ...baseOptions, mmprojPath: files.visionProjector });
    } catch (error) {
      if (!isVisionProjectorLoadError(error, files.visionProjector)) throw error;
      model = await loadQwenImage(baseOptions);
      createOnlyFallback = true;
    }
  } else {
    model = await loadQwenImage(baseOptions);
  }
  return {
    ...(createOnlyFallback ? { tasks: ['create'] as const } : {}),
    generate: (options, run) => generateImage(model, options, run),
    edit: createOnlyFallback
      ? async () => {
          throw new Error(`${entry.name} cannot edit because its vision projector could not be loaded`);
        }
      : (options, run) => editImages(model, options, run),
    dispose: () => model.dispose(),
    isModelThreadHealthy: () => model.isModelThreadHealthy(),
    modelThreadPanicReason: () => model.modelThreadPanicReason(),
  };
}

export interface ImageCapabilityOptions {
  /** Read per call: the host replaces the list while it runs. */
  entries: () => readonly DiscoveredImageModel[];
  registry: ModelRegistry;
  load: (entry: DiscoveredImageModel, speed: ImageSpeed, offload: boolean) => Promise<ImagePipeline>;
  /** Optional prompt rewriter loader; defaults to {@link loadImagePromptRewriter}. */
  loadPromptRewriter?: (
    entry: DiscoveredImageModel,
    task: ImageTask,
    options?: LoadImagePromptRewriterOptions,
  ) => Promise<ImagePromptRewriter>;
  /** Frees the chat models and hands their memory back to macOS. */
  releaseChat: () => Promise<void>;
  memory?: () => ImageMemory;
}

export interface ImageCapability extends CapabilityAdapter {
  /** Makes `name` at `speed` the loaded pipeline. Runs in the writer slot. */
  resolve(name: string, speed: ImageSpeed): Promise<void>;
  /** Whether prompt rewriter weights are installed for `(name, task)`. */
  hasPromptRewriter(name: string, task: ImageTask): boolean;
  /** Makes the prompt rewriter for `(name, task)` resident in `registry.images`. Runs in the writer slot. */
  resolvePromptRewriter(name: string, task: ImageTask): Promise<void>;
}

export function imageCapability(options: ImageCapabilityOptions): ImageCapability {
  const {
    entries,
    registry,
    load,
    loadPromptRewriter = loadImagePromptRewriter,
    releaseChat,
    memory = machineMemory,
  } = options;
  const created = Math.floor(Date.now() / 1000);
  let loadedProjector: string | undefined;

  const hasPromptRewriter = (name: string, task: ImageTask): boolean => {
    const entry = entries().find((e) => e.name === name);
    return entry !== undefined && hasPromptRewriterFiles(task, entry.files);
  };

  const resolve = async (name: string, speed: ImageSpeed): Promise<void> => {
    const entry = entries().find((e) => e.name === name);
    if (entry === undefined) throw new Error(`Unknown image model ${name}`);
    const projector = await projectorStamp(entry.files.visionProjector);
    if (
      registry.images.holds(name, speed) &&
      (entry.tasks.every((task) => registry.images.resident?.tasks.includes(task)) ||
        (projector !== undefined && projector === loadedProjector))
    )
      return;
    const sizes = await fileSizes(entry);
    await registry.images.disposePipeline();
    loadedProjector = undefined;
    // Keep a co-resident prompt rewriter for this model across diffusion loads; dispose any non-co-resident
    // or foreign prompt rewriter before planning diffusion memory.
    const existingRewriter = registry.images.promptRewriter;
    if (existingRewriter !== null && (!existingRewriter.coResident || existingRewriter.model !== entry.name)) {
      await registry.images.disposePromptRewriter();
    }
    const now = memory();
    if (now.totalBytes < IMAGE_MIN_MEMORY_GB * GIB)
      throw new ImageError('out_of_memory', `Pictures need ${IMAGE_MIN_MEMORY_GB} GB of memory`, 503);
    let available = now.availableBytes();
    let plan = planImageLoad(sizes, { ...now, availableBytes: () => available });
    const cacheBytes = positiveBytes(now.cacheBytes);
    if (
      now.activeBytes + plan.needBytes <= sharedLimit(now) &&
      available !== undefined &&
      available < plan.needBytes &&
      cacheBytes > 0 &&
      now.clearCache !== undefined
    ) {
      // On discrete CUDA, freed MLX buffers sit in MLX's caching allocator pool and make raw
      // NVML/CUDA free VRAM look artificially low. Reclaim the cache and re-probe VRAM before
      // deciding whether resident chat models must be evicted.
      now.clearCache();
      // If the post-trim probe fails (`undefined`), preserve the last known low VRAM reading
      // rather than overwriting it with `undefined` and bypassing admission.
      available = now.availableBytes() ?? available;
      plan = planImageLoad(sizes, { ...now, cacheBytes: 0, availableBytes: () => available });
    }
    if (plan.releaseChat) {
      await releaseChat();
      available = now.availableBytes() ?? available;
    }
    // On unified memory (macOS), the OS can reclaim idle host pages so 60% immediately free suffices;
    // on discrete CUDA, VRAM held by other GPU processes cannot be reclaimed, so require full needBytes.
    const minAvailable = now.unifiedMemory === false ? plan.needBytes : plan.needBytes * MIN_AVAILABLE_PART;
    if (available !== undefined && available < minAvailable && registry.images.promptRewriter !== null) {
      // If a co-resident prompt rewriter is still holding memory when diffusion runs short, evict it as a fallback.
      await registry.images.disposePromptRewriter();
      available = now.availableBytes() ?? available;
    }
    if (available !== undefined && available < minAvailable)
      throw new ImageError('out_of_memory', 'Not enough free memory to load the image model', 503);
    const pipeline = await load(entry, speed, plan.offload);
    const loadedTasks = pipeline.tasks ?? entry.tasks;
    const failedProjector =
      projector !== undefined && entry.tasks.includes('edit') && !loadedTasks.includes('edit') ? projector : undefined;
    registry.images.set({
      name: entry.name,
      tasks: loadedTasks,
      speed,
      pipeline,
      ...(failedProjector !== undefined ? { failedProjector } : {}),
    });
    loadedProjector = projector;
  };

  const resolvePromptRewriter = async (name: string, task: ImageTask): Promise<void> => {
    const entry = entries().find((e) => e.name === name);
    if (entry === undefined) throw new Error(`Unknown image model ${name}`);
    if (!hasPromptRewriterFiles(task, entry.files)) {
      throw new ImageError(
        'prompt_rewriter_unavailable',
        'Prompt rewriter weights are not installed for this task.',
        400,
      );
    }
    const modelPath = task === 'create' ? entry.files.promptRewriterCreate! : entry.files.promptRewriterEdit!;
    const mmprojPath = task === 'edit' ? entry.files.promptRewriterEditProjector : undefined;
    const current = registry.images.promptRewriter;
    if (
      current !== null &&
      current.model === entry.name &&
      current.task === task &&
      current.path === modelPath &&
      current.mmprojPath === mmprojPath &&
      current.coResident
    ) {
      return;
    }
    const [imageSizes, rewriterBytes] = await Promise.all([fileSizes(entry), rewriterFileBytes(entry, task)]);
    const initialMemory = memory();
    if (initialMemory.totalBytes < IMAGE_MIN_MEMORY_GB * GIB)
      throw new ImageError('out_of_memory', `Pictures need ${IMAGE_MIN_MEMORY_GB} GB of memory`, 503);
    const initialLimit = sharedLimit(initialMemory);
    const initialPlan = planPromptRewriterLoad(rewriterBytes, imageSizes, initialMemory);
    if (!initialPlan.fits) {
      throw new ImageError(
        'out_of_memory',
        `Not enough memory to load the prompt rewriter (needs ${(initialPlan.needBytes / GIB).toFixed(1)} GiB, limit ${(initialLimit / GIB).toFixed(1)} GiB)`,
        503,
      );
    }
    await registry.images.disposePromptRewriter();
    if (!initialPlan.coResident && registry.images.resident !== null) {
      await registry.images.disposePipeline();
      loadedProjector = undefined;
      resolveClearCache()();
    }
    const now = memory();
    let available = now.availableBytes();
    const limit = sharedLimit(now);
    let plan = planPromptRewriterLoad(rewriterBytes, imageSizes, { ...now, availableBytes: () => available });
    if (!plan.fits) {
      throw new ImageError(
        'out_of_memory',
        `Not enough memory to load the prompt rewriter (needs ${(plan.needBytes / GIB).toFixed(1)} GiB, limit ${(limit / GIB).toFixed(1)} GiB)`,
        503,
      );
    }
    const cacheBytes = positiveBytes(now.cacheBytes);
    if (
      now.activeBytes + plan.needBytes <= limit &&
      available !== undefined &&
      available < plan.needBytes &&
      cacheBytes > 0 &&
      now.clearCache !== undefined
    ) {
      now.clearCache();
      available = now.availableBytes() ?? available;
      plan = planPromptRewriterLoad(rewriterBytes, imageSizes, {
        ...now,
        cacheBytes: 0,
        availableBytes: () => available,
      });
    }
    if (plan.releaseChat) {
      await releaseChat();
      available = now.availableBytes() ?? available;
    }
    const minAvailable = now.unifiedMemory === false ? plan.needBytes : plan.needBytes * MIN_AVAILABLE_PART;
    let coResident = plan.coResident;
    if (available !== undefined && available < minAvailable && registry.images.resident !== null) {
      await registry.images.disposePipeline();
      loadedProjector = undefined;
      resolveClearCache()();
      coResident = false;
      available = now.availableBytes() ?? available;
    }
    if (available !== undefined && available < minAvailable)
      throw new ImageError('out_of_memory', 'Not enough free memory to load the prompt rewriter', 503);
    const rewriter = await loadPromptRewriter(entry, task, {
      weightBytes: rewriterBytes,
      limitBytes: limit,
    });
    registry.images.setPromptRewriter({
      model: entry.name,
      task,
      rewriter,
      coResident,
      path: modelPath,
      ...(mmprojPath !== undefined ? { mmprojPath } : {}),
    });
  };

  return {
    kind: 'image',
    listModels: () => entries().map((entry) => imageModelEntry(entry.name, created, entry.tasks)),
    hasResident: (name) => registry.images.resident?.name === name,
    hasPromptRewriter,
    resolve,
    resolvePromptRewriter,
    resolveModel: (name) => resolve(name, 'fine'),
    disposeAll: async () => {
      loadedProjector = undefined;
      await registry.images.disposeAll();
    },
  };
}
