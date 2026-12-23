/**
 * Native image generation and multi-image editing (`Qwen-Image-2.1`) on Apple Silicon via MLX.
 */
import { randomBytes } from 'node:crypto';
import { chmod, mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';

import {
  QwenImageCancellation,
  QwenImageModel,
  type QwenImageEditOptions,
  type QwenImageGenerateOptions,
  type QwenImageLoadOptions,
  type QwenImageResult,
  type QwenImageStep,
} from '@mlx-node/core';

import { MAX_EDIT_IMAGES, MAX_INPUT_IMAGE_BYTES, MAX_TOTAL_INPUT_IMAGE_BYTES } from './catalog.js';

export {
  QwenImageCancellation,
  QwenImageModel,
  type QwenImageEditOptions,
  type QwenImageGenerateOptions,
  type QwenImageLoadOptions,
  type QwenImageResult,
  type QwenImageStep,
};

export * from './prompt-rewrite.js';
export * from './prompt-rewriter.js';

/** Recommended `[width, height]` presets for Qwen-Image-2.1 generation (multiples of 32). */
export const QWEN_IMAGE_ASPECT_RATIOS = {
  '1:1': [2048, 2048],
  '16:9': [2752, 1536],
  '9:16': [1536, 2752],
  '4:3': [2400, 1792],
  '3:4': [1792, 2400],
  '3:2': [2528, 1696],
  '2:3': [1696, 2528],
} as const satisfies Record<string, readonly [width: number, height: number]>;

export type QwenImageAspectRatio = keyof typeof QWEN_IMAGE_ASPECT_RATIOS;

/** Image input accepted by file/buffer editing helpers: a file path or encoded PNG/JPEG/WebP bytes. */
export type ImageInput = string | Buffer;

/** Options for {@link editImagesToFile}, accepting file paths or encoded buffers for `images`. */
export interface QwenImageEditInputOptions extends Omit<QwenImageEditOptions, 'images'> {
  /** One or more reference images as file paths or encoded PNG/JPEG/WebP buffers. */
  images: readonly ImageInput[];
}

/** Load a Qwen-Image pipeline (`Qwen-Image-2.1`). */
export function loadQwenImage(options: QwenImageLoadOptions): Promise<QwenImageModel> {
  return QwenImageModel.load(options);
}

/** Watch or stop one run. */
export interface QwenImageRunOptions {
  /** Stops the run before its next denoising step; the call then rejects with the signal's reason. */
  signal?: AbortSignal;
  /** Called with each finished denoising step and a small JPEG of the picture so far. */
  onStep?: (step: QwenImageStep) => void;
}

async function watched(
  { signal, onStep }: QwenImageRunOptions,
  start: (onStep?: (step: QwenImageStep) => void, cancellation?: QwenImageCancellation) => Promise<QwenImageResult>,
): Promise<QwenImageResult> {
  signal?.throwIfAborted();
  if (signal === undefined) return start(onStep);
  const cancellation = new QwenImageCancellation();
  const cancel = (): void => cancellation.cancel();
  signal.addEventListener('abort', cancel, { once: true });
  try {
    return await start(onStep, cancellation);
  } catch (error) {
    signal.throwIfAborted();
    throw error;
  } finally {
    signal.removeEventListener('abort', cancel);
  }
}

/** Generate a picture from words. `run` watches or stops it. */
export function generateImage(
  model: QwenImageModel,
  options: QwenImageGenerateOptions,
  run: QwenImageRunOptions = {},
): Promise<QwenImageResult> {
  return watched(run, (onStep, cancellation) => model.generate(options, onStep, cancellation));
}

/** Edit or combine encoded pictures. `run` watches or stops it. */
export function editImages(
  model: QwenImageModel,
  options: QwenImageEditOptions,
  run: QwenImageRunOptions = {},
): Promise<QwenImageResult> {
  return watched(run, (onStep, cancellation) => model.edit(options, onStep, cancellation));
}

async function resolveEditImageBuffers(inputs: readonly ImageInput[]): Promise<Buffer[]> {
  if (inputs.length < 1 || inputs.length > MAX_EDIT_IMAGES) {
    throw new RangeError(
      `editImagesToFile requires between 1 and ${MAX_EDIT_IMAGES} input images, got ${inputs.length}`,
    );
  }

  let totalBytes = 0;
  const buffers: Buffer[] = [];

  for (let idx = 0; idx < inputs.length; idx++) {
    const input = inputs[idx];
    let buf: Buffer;
    if (typeof input === 'string') {
      const info = await stat(input);
      if (!info.isFile()) {
        throw new Error(`editImagesToFile: input image ${idx} is not a regular file: ${input}`);
      }
      if (info.size <= 0 || info.size > MAX_INPUT_IMAGE_BYTES) {
        throw new RangeError(
          `editImagesToFile: input image ${idx} size ${info.size} bytes must be in 1..=${MAX_INPUT_IMAGE_BYTES}`,
        );
      }
      if (totalBytes + info.size > MAX_TOTAL_INPUT_IMAGE_BYTES) {
        throw new RangeError(
          `editImagesToFile: total input image bytes exceed max ${MAX_TOTAL_INPUT_IMAGE_BYTES} bytes`,
        );
      }
      buf = await readFile(input);
      if (buf.length <= 0 || buf.length > MAX_INPUT_IMAGE_BYTES) {
        throw new RangeError(
          `editImagesToFile: input image ${idx} size ${buf.length} bytes must be in 1..=${MAX_INPUT_IMAGE_BYTES}`,
        );
      }
    } else {
      if (input.length <= 0 || input.length > MAX_INPUT_IMAGE_BYTES) {
        throw new RangeError(
          `editImagesToFile: input image ${idx} size ${input.length} bytes must be in 1..=${MAX_INPUT_IMAGE_BYTES}`,
        );
      }
      buf = input;
    }

    totalBytes += buf.length;
    if (totalBytes > MAX_TOTAL_INPUT_IMAGE_BYTES) {
      throw new RangeError(`editImagesToFile: total input image bytes exceed max ${MAX_TOTAL_INPUT_IMAGE_BYTES} bytes`);
    }
    buffers.push(buf);
  }

  return buffers;
}

async function writeFileAtomic(outputPath: string, data: Buffer): Promise<void> {
  const dir = dirname(outputPath);
  let existingMode: number | undefined;
  if (process.platform !== 'win32') {
    try {
      const st = await stat(outputPath);
      existingMode = st.mode & 0o777;
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') {
        throw err;
      }
    }
  }

  await mkdir(dir, { recursive: true });
  const tmpPath = join(dir, `.${basename(outputPath)}.${process.pid}.${randomBytes(6).toString('hex')}.tmp`);
  try {
    await writeFile(tmpPath, data, { flag: 'wx', mode: 0o600 });
    if (process.platform !== 'win32' && existingMode !== undefined) {
      await chmod(tmpPath, existingMode);
    }
    await rename(tmpPath, outputPath);
  } catch (err) {
    await rm(tmpPath, { force: true }).catch(() => {});
    throw err;
  }
}

/**
 * Generate an image from a text prompt and write the resulting PNG to `outputPath`.
 * Parent directories are created automatically if they do not exist.
 */
export async function generateImageToFile(
  model: QwenImageModel,
  options: QwenImageGenerateOptions,
  outputPath: string,
  run: QwenImageRunOptions = {},
): Promise<QwenImageResult> {
  const result = await generateImage(model, options, run);
  await writeFileAtomic(outputPath, result.png);
  return result;
}

/**
 * Edit or combine one or more input images (file paths or encoded PNG/JPEG/WebP buffers)
 * and write the resulting PNG to `outputPath`. Parent directories are created automatically.
 */
export async function editImagesToFile(
  model: QwenImageModel,
  options: QwenImageEditInputOptions,
  outputPath: string,
  run: QwenImageRunOptions = {},
): Promise<QwenImageResult> {
  const images = await resolveEditImageBuffers(options.images);
  const result = await editImages(model, { ...options, images }, run);
  await writeFileAtomic(outputPath, result.png);
  return result;
}
