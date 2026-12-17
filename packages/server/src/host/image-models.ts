import { stat } from 'node:fs/promises';
import { totalmem } from 'node:os';

import { hostRuntimeStats, memoryStats } from '@mlx-node/core';
import {
  IMAGE_MIN_MEMORY_GB,
  vaeConfigPath,
  type DiscoveredImageModel,
  type ImageFileRole,
  type ImageSpeed,
} from '@mlx-node/image/catalog';

import { imageModelEntry, type ImagePipeline } from '../image-registry.js';
import { ImageError } from '../image-service.js';
import type { ModelRegistry } from '../registry.js';
import type { CapabilityAdapter } from './capability-models.js';

const GIB = 1024 ** 3;
/** Below this much memory the pipeline keeps one stage loaded at a time. */
const WHOLE_PIPELINE_MIN_BYTES = 48 * GIB;
/** What a run needs beside the weights: latents, attention buffers and the VAE's decode. */
const WORKING_BYTES = 4 * GIB;
/** Part of the memory MLX may wire that a chat model and an image model may fill together. */
const SHARED_FILL = 0.85;
/** Part of the need that must be free. macOS takes the rest from other apps' idle pages. */
const MIN_AVAILABLE_PART = 0.6;

export interface ImageMemory {
  /** Physical memory of this machine. */
  totalBytes: number;
  /** Bytes MLX holds now. */
  activeBytes: number;
  /** Most bytes MLX may wire; 0 when unknown. */
  wiredLimitBytes: number;
  /** Memory the host can give now; undefined when unknown. */
  availableBytes: () => number | undefined;
}

export interface ImageLoadPlan {
  /** Load the text encoder, the transformer and the VAE one after the other. */
  offload: boolean;
  needBytes: number;
  /** The chat models must leave first. */
  releaseChat: boolean;
}

export function planImageLoad(sizes: Partial<Record<ImageFileRole, number>>, memory: ImageMemory): ImageLoadPlan {
  const entries = Object.entries(sizes) as [ImageFileRole, number][];
  const of = (...roles: ImageFileRole[]): number =>
    entries.reduce((sum, [role, bytes]) => (roles.includes(role) ? sum + bytes : sum), 0);
  const encoder = of('textEncoder', 'visionProjector');
  const transformer = of('createTransformer', 'editTransformer', 'createFastLora', 'editFastLora');
  const vae = of('vae');
  const offload = memory.totalBytes < WHOLE_PIPELINE_MIN_BYTES;
  const needBytes = (offload ? Math.max(encoder, transformer, vae) : encoder + transformer + vae) + WORKING_BYTES;
  const limit = (memory.wiredLimitBytes || memory.totalBytes * 0.75) * SHARED_FILL;
  const available = memory.availableBytes();
  return {
    offload,
    needBytes,
    releaseChat: memory.activeBytes + needBytes > limit || (available !== undefined && available < needBytes),
  };
}

const machineMemory = (): ImageMemory => {
  const { active, wiredLimit } = memoryStats();
  return {
    totalBytes: totalmem(),
    activeBytes: active,
    wiredLimitBytes: wiredLimit,
    availableBytes: () => hostRuntimeStats()?.hostAvailableBytes,
  };
};

const fileSizes = async (
  entry: DiscoveredImageModel,
  speed: ImageSpeed,
): Promise<Partial<Record<ImageFileRole, number>>> => {
  const sizes: Partial<Record<ImageFileRole, number>> = {};
  for (const [role, path] of Object.entries(entry.files) as [ImageFileRole, string][]) {
    if (role === 'tokenizer') continue;
    if (speed === 'fine' && (role === 'createFastLora' || role === 'editFastLora')) continue;
    sizes[role] = (await stat(path)).size;
  }
  return sizes;
};

/** Loads the native pipeline of `entry`. */
export async function loadImagePipeline(
  entry: DiscoveredImageModel,
  speed: ImageSpeed,
  offload: boolean,
): Promise<ImagePipeline> {
  const { files, task } = entry;
  const transformer = task === 'edit' ? files.editTransformer : files.createTransformer;
  const lora = task === 'edit' ? files.editFastLora : files.createFastLora;
  if (
    transformer === undefined ||
    files.textEncoder === undefined ||
    files.vae === undefined ||
    files.tokenizer === undefined
  )
    throw new Error(`${entry.name} is not complete`);
  const { editImages, generateImage, loadQwenImage } = await import('@mlx-node/image');
  const model = await loadQwenImage({
    transformerPath: transformer,
    textEncoderPath: files.textEncoder,
    ...(task === 'edit' && files.visionProjector !== undefined ? { mmprojPath: files.visionProjector } : {}),
    vaePath: files.vae,
    vaeConfigPath: vaeConfigPath(files.vae),
    tokenizerDir: files.tokenizer,
    ...(speed === 'fast' && lora !== undefined ? { loraPath: lora, lightning: true } : {}),
    offload,
  });
  return {
    generate: (options, run) => generateImage(model, options, run),
    edit: (options, run) => editImages(model, options, run),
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
  const resolve = async (name: string, speed: ImageSpeed): Promise<void> => {
    if (registry.images.holds(name, speed)) return;
    const entry = entries().find((e) => e.name === name);
    if (entry === undefined) throw new Error(`Unknown image model ${name}`);
    const sizes = await fileSizes(entry, speed);
    await registry.images.disposeAll();
    const now = memory();
    if (now.totalBytes < IMAGE_MIN_MEMORY_GB * GIB)
      throw new ImageError('out_of_memory', `Pictures need ${IMAGE_MIN_MEMORY_GB} GB of memory`, 503);
    const plan = planImageLoad(sizes, now);
    if (plan.releaseChat) await releaseChat();
    const available = now.availableBytes();
    if (available !== undefined && available < plan.needBytes * MIN_AVAILABLE_PART)
      throw new ImageError('out_of_memory', 'Not enough free memory to load the image model', 503);
    const pipeline = await load(entry, speed, plan.offload);
    registry.images.set({ name: entry.name, task: entry.task, speed, pipeline });
  };
  return {
    kind: 'image',
    listModels: () => entries().map((entry) => imageModelEntry(entry.name, created)),
    hasResident: (name) => registry.images.resident?.name === name,
    resolve,
    resolveModel: (name) => resolve(name, 'fast'),
    disposeAll: () => registry.images.disposeAll(),
  };
}
