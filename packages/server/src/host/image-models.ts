import { stat } from 'node:fs/promises';
import { totalmem } from 'node:os';

import * as core from '@mlx-node/core';
import { hostRuntimeStats, memoryStats, type RuntimeCapabilities } from '@mlx-node/core';
import {
  fileIdentityStamp,
  IMAGE_MIN_MEMORY_GB,
  vaeConfigPath,
  type DiscoveredImageModel,
  type ImageFileRole,
  type ImageSpeed,
} from '@mlx-node/image/catalog';

import { resolveClearCache } from '../idle-sweeper.js';
import { imageModelEntry, type ImagePipeline } from '../image-registry.js';
import { ImageError } from '../image-service.js';
import type { ModelRegistry } from '../registry.js';
import { isMemoryRefusal } from '../weight-residency.js';
import type { CapabilityAdapter } from './capability-models.js';

const GIB = 1024 ** 3;
/** Below this much memory the pipeline keeps one stage loaded at a time. */
const WHOLE_PIPELINE_MIN_BYTES = 32 * GIB;
/** What a run needs beside the weights: latents, attention buffers and the VAE's decode. */
const WORKING_BYTES = 4 * GIB;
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

const fileSizes = async (entry: DiscoveredImageModel): Promise<Partial<Record<ImageFileRole, number>>> => {
  const sizes: Partial<Record<ImageFileRole, number>> = {};
  const roles = (Object.entries(entry.files) as [ImageFileRole, string][]).filter(([role]) => role !== 'tokenizer');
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
  /** Frees the chat models and hands their memory back to macOS. */
  releaseChat: () => Promise<void>;
  memory?: () => ImageMemory;
}

export interface ImageCapability extends CapabilityAdapter {
  /** Makes `name` at `speed` the loaded pipeline. Runs in the writer slot. */
  resolve(name: string, speed: ImageSpeed): Promise<void>;
}

export function imageCapability(options: ImageCapabilityOptions): ImageCapability {
  const { entries, registry, load, releaseChat, memory = machineMemory } = options;
  const created = Math.floor(Date.now() / 1000);
  let loadedProjector: string | undefined;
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
    await registry.images.disposeAll();
    loadedProjector = undefined;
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
  return {
    kind: 'image',
    listModels: () => entries().map((entry) => imageModelEntry(entry.name, created, entry.tasks)),
    hasResident: (name) => registry.images.resident?.name === name,
    resolve,
    resolveModel: (name) => resolve(name, 'fast'),
    disposeAll: async () => {
      loadedProjector = undefined;
      await registry.images.disposeAll();
    },
  };
}
