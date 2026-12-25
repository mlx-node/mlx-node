import type { IncomingMessage, ServerResponse } from 'node:http';

import type { QwenImageResult, QwenImageStep, RewritePromptResult } from '@mlx-node/image';
import {
  IMAGE_STEPS,
  MAX_EDIT_IMAGES,
  MAX_INPUT_IMAGE_BYTES,
  MAX_TOTAL_INPUT_IMAGE_BYTES,
  type ImageModelName,
  type ImageSpeed,
  type ImageTask,
} from '@mlx-node/image/catalog';
import { calculateDimensions, resolveRewriteSize } from '@mlx-node/image/prompt-rewrite';

import { decodeBase64Strict } from './base64.js';
import { modelNotFoundText } from './errors.js';
import type { PublicModelEntry } from './handler.js';
import type { IdleSweeper } from './idle-sweeper.js';
import { readImageDimensions } from './image-dimensions.js';
import { ImageQueueFullError, type ImageRunControl, imageSupportsTask, imageTasksOf } from './image-registry.js';
import type { ModelWorkCoordinator } from './model-work-coordinator.js';
import type { ModelRegistry } from './registry.js';
import { beginSSE, endSSE, writeSSEEvent } from './streaming.js';
import { isMemoryRefusal } from './weight-residency.js';

/** A prompt above this many bytes is refused by the engine as well. */
const MAX_CREATE_BODY_BYTES = 1024 * 1024;
const MAX_EDIT_BODY_BYTES = Math.ceil((MAX_TOTAL_INPUT_IMAGE_BYTES * 4) / 3) + 1024 * 1024;
const MAX_SIDE = 4096;
/** A chat load between this run's load and its turn takes the pipeline away; the run then loads again. */
const MAX_LOADS_PER_RUN = 3;

export class ImageError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status = 400,
  ) {
    super(message);
  }
}

interface ImageRequest {
  model: string;
  prompt: string;
  negativePrompt?: string;
  width?: number;
  height?: number;
  autoSize: boolean;
  seed?: number;
  speed: ImageSpeed;
  stream: boolean;
  rewritePrompt?: boolean;
  targetResolution?: 1024 | 2048;
  images: Buffer[];
}

export interface ImageRewriteRequest {
  model: ImageModelName;
  task: ImageTask;
  prompt: string;
  images: Buffer[];
  signal: AbortSignal;
}

export interface ImageServiceOptions {
  registry: ModelRegistry;
  coordinator: ModelWorkCoordinator;
  idleSweeper?: IdleSweeper | null;
  /** Loads `name` at `speed`, in the writer slot. Absent = this server has no image models. */
  resolveImageModel?: (name: ImageModelName, speed: ImageSpeed) => Promise<void>;
  /** Whether prompt rewriter weights are installed for `(name, task)`. */
  hasPromptRewriter?: (name: ImageModelName, task: ImageTask) => boolean;
  /** Loads the prompt rewriter for `(name, task)` into `registry.images`, in the writer slot. */
  resolvePromptRewriter?: (name: ImageModelName, task: ImageTask) => Promise<void>;
  /** Whether current host memory headroom suffices for a warm diffusion run without evicting prompt rewriters. */
  hasDiffusionHeadroom?: () => boolean;
  /** Reclaims resident prompt rewriters (in the writer slot) until warm diffusion headroom recovers. */
  reclaimDiffusionHeadroom?: (signal?: AbortSignal) => Promise<void>;
  /** Optional direct prompt rewriter hook (primarily for unit tests or custom integrations). */
  rewritePrompt?: (request: ImageRewriteRequest) => Promise<RewritePromptResult>;
  listModels?: () => PublicModelEntry[];
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

/** `"1024x768"`; undefined when it is not one. */
export function parseImageSize(size: string): { width: number; height: number } | undefined {
  const parts = size.split('x');
  if (parts.length !== 2) return undefined;
  const [width, height] = parts.map((part) => (String(Number(part)) === part ? Number(part) : Number.NaN));
  for (const side of [width, height])
    if (side === undefined || !Number.isInteger(side) || side < 32 || side > MAX_SIDE || side % 32 !== 0)
      return undefined;
  return { width: width!, height: height! };
}

export function parseImageBody(body: unknown, task: ImageTask): ImageRequest {
  const bad = (message: string): never => {
    throw new ImageError('invalid_request', message);
  };
  if (!isRecord(body)) return bad('Request body must be a JSON object');
  if (typeof body.model !== 'string' || body.model === '') return bad('"model" must be a model name');
  if (typeof body.prompt !== 'string' || body.prompt.trim() === '') return bad('"prompt" must not be empty');
  if (body.negative_prompt !== undefined && typeof body.negative_prompt !== 'string')
    return bad('"negative_prompt" must be a string');
  if (body.speed !== undefined && body.speed !== 'fast' && body.speed !== 'fine')
    return bad('"speed" must be "fast" or "fine"');
  if (body.stream !== undefined && typeof body.stream !== 'boolean') return bad('"stream" must be true or false');
  if (body.rewrite_prompt !== undefined && typeof body.rewrite_prompt !== 'boolean')
    return bad('"rewrite_prompt" must be true or false');
  if (body.target_resolution !== undefined && body.target_resolution !== 1024 && body.target_resolution !== 2048)
    return bad('"target_resolution" must be 1024 or 2048');
  if (
    body.seed !== undefined &&
    (typeof body.seed !== 'number' || !Number.isSafeInteger(body.seed) || Object.is(body.seed, -0) || body.seed < 0)
  )
    return bad('"seed" must be a whole number from 0');
  const autoSize = body.size === 'auto';
  const size =
    body.size === undefined || autoSize ? undefined : parseImageSize(typeof body.size === 'string' ? body.size : '');
  if (body.size !== undefined && !autoSize && size === undefined)
    return bad(`"size" must be "auto" or "<width>x<height>", each side a multiple of 32 from 32 to ${MAX_SIDE}`);
  const images: Buffer[] = [];
  if (task === 'create') {
    if (body.images !== undefined) return bad('"images" needs /v1/images/edits');
  } else {
    if (!Array.isArray(body.images) || body.images.length < 1 || body.images.length > MAX_EDIT_IMAGES)
      return bad(`"images" must hold 1 to ${MAX_EDIT_IMAGES} pictures`);
    let total = 0;
    for (const [index, item] of body.images.entries()) {
      const encoded: unknown = isRecord(item) ? item.b64_json : undefined;
      if (typeof encoded !== 'string') return bad(`"images[${index}].b64_json" must be a base64 string`);
      let bytes: Uint8Array;
      try {
        bytes = decodeBase64Strict(encoded);
      } catch {
        return bad(`"images[${index}].b64_json" is not valid base64`);
      }
      total += bytes.length;
      if (bytes.length > MAX_INPUT_IMAGE_BYTES || total > MAX_TOTAL_INPUT_IMAGE_BYTES)
        throw new ImageError('input_too_large', 'The pictures are too large', 413);
      images.push(Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    }
  }
  return {
    model: body.model,
    prompt: body.prompt,
    ...(typeof body.negative_prompt === 'string' ? { negativePrompt: body.negative_prompt } : {}),
    ...size,
    autoSize,
    ...(typeof body.seed === 'number' ? { seed: body.seed } : {}),
    speed: body.speed ?? 'fine',
    stream: body.stream === true,
    ...(typeof body.rewrite_prompt === 'boolean' ? { rewritePrompt: body.rewrite_prompt } : {}),
    ...(body.target_resolution === 1024 || body.target_resolution === 2048
      ? { targetResolution: body.target_resolution }
      : {}),
    images,
  };
}

const textOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

const isAbortError = (error: unknown): boolean =>
  (error instanceof ImageError && error.code === 'cancelled') ||
  (error instanceof Error && error.name === 'AbortError') ||
  (error as { code?: unknown } | null)?.code === 'ABORT_ERR';

const isGpuOutOfMemory = (error: unknown): boolean => {
  const text = textOf(error).toLowerCase();
  return text.includes('insufficient memory') || text.includes('outofmemory') || isMemoryRefusal(error);
};

function imageError(error: unknown): ImageError {
  if (error instanceof ImageError) return error;
  if (error instanceof ImageQueueFullError) return new ImageError('queue_full', error.message, 429);
  if (isGpuOutOfMemory(error)) return new ImageError('out_of_memory', 'Not enough memory for this picture', 503);
  if ((error as { code?: unknown } | null)?.code === 'InvalidArg')
    return new ImageError('invalid_request', textOf(error));
  return new ImageError('image_generation_failed', textOf(error), 500);
}

/** What a run tells its caller while it waits, loads, rewrites and draws. */
interface Progress {
  status: (
    status: 'waiting' | 'loading' | 'rewriting' | 'encoding',
    meta?: { width?: number; height?: number; revisedPrompt?: string },
  ) => void;
  step?: (step: QwenImageStep) => void;
}

/** One request without its words and pictures, for the request log. */
export interface ImageMetrics {
  state: 'running' | 'completed' | 'error' | 'cancelled';
  errorCode?: string;
  model?: string;
  speed?: ImageSpeed;
  sources?: number;
  width?: number;
  height?: number;
  steps?: number;
  timings?: ReturnType<typeof timingsOf>;
}
const metrics = new WeakMap<ServerResponse, ImageMetrics>();
export const imageMetrics = (res: ServerResponse): ImageMetrics | undefined => metrics.get(res);

interface Finished {
  result: QwenImageResult;
  speed: ImageSpeed;
  model: string;
  loadMs: number;
  revisedPrompt?: string;
  rewriteMs?: number;
}

const timingsOf = ({ result, loadMs, rewriteMs }: Finished) => ({
  ...(rewriteMs !== undefined ? { rewrite_ms: Math.round(rewriteMs) } : {}),
  load_ms: Math.round(loadMs),
  encode_ms: Math.round(result.encodeMs),
  denoise_ms: Math.round(result.denoiseMs),
  decode_ms: Math.round(result.decodeMs),
});

/** `/v1/images/*`: one picture at a time, with its steps as server-sent events. */
export class ImageService {
  private readonly active = new Map<AbortController, Promise<void>>();
  /** Pipelines or prompt rewriters that load now. One goes on to its end after its run was stopped. */
  private loads = 0;
  private closing = false;
  private closePromise?: Promise<void>;

  constructor(private readonly deps: ImageServiceOptions) {}

  async handle(req: IncomingMessage, res: ServerResponse, path: string): Promise<void> {
    const task = path === '/v1/images/generations' ? 'create' : path === '/v1/images/edits' ? 'edit' : undefined;
    const method = path === '/v1/images/state' ? 'GET' : 'POST';
    if (task === undefined && path !== '/v1/images/state' && path !== '/v1/images/unload') {
      this.fail(res, new ImageError('not_found', 'Not found', 404));
      return;
    }
    if (req.method !== method) {
      res.writeHead(405, { Allow: method });
      res.end();
      return;
    }
    if (path === '/v1/images/state') {
      this.json(res, this.state());
      return;
    }
    if (this.closing) {
      this.fail(res, new ImageError('server_shutdown', 'The engine stops', 503));
      return;
    }
    if (task === undefined) {
      await this.unload(res);
      return;
    }
    await this.draw(req, res, task);
  }

  private state() {
    const { images } = this.deps.registry;
    const { resident, promptRewriter } = images;
    return {
      resident:
        resident === null
          ? null
          : {
              model: resident.name,
              tasks: resident.tasks,
              speed: resident.speed,
              ...(resident.failedProjector !== undefined ? { failed_projector: resident.failedProjector } : {}),
            },
      prompt_rewriter:
        promptRewriter === null
          ? null
          : {
              model: promptRewriter.model,
              task: promptRewriter.task,
            },
      running: images.pending > 0,
      waiting: images.queueDepth,
    };
  }

  private async unload(res: ServerResponse): Promise<void> {
    const { registry, coordinator } = this.deps;
    const unloaded: string[] = [];
    if (registry.images.resident !== null || registry.images.promptRewriter !== null || this.loads > 0)
      await coordinator.withWeightRelease(async () => {
        const names = new Set<string>();
        if (registry.images.resident !== null) names.add(registry.images.resident.name);
        for (const rewriter of registry.images.promptRewriters) names.add(rewriter.model);
        if (names.size === 0) return;
        await registry.images.disposeAll();
        unloaded.push(...names);
      });
    this.json(res, { unloaded });
  }

  private async draw(req: IncomingMessage, res: ServerResponse, task: ImageTask): Promise<void> {
    const controller = new AbortController();
    const { signal } = controller;
    const disconnect = (): void => {
      if (!res.writableFinished) controller.abort(new ImageError('cancelled', 'Client disconnected', 499));
    };
    req.on('aborted', disconnect);
    res.on('close', disconnect);
    res.on('error', disconnect);
    const record: ImageMetrics = { state: 'running' };
    metrics.set(res, record);
    const operation = Promise.resolve().then(async () => {
      let streaming = false;
      try {
        const limit = task === 'edit' ? MAX_EDIT_BODY_BYTES : MAX_CREATE_BODY_BYTES;
        const request = parseImageBody(await readJson(req, signal, limit), task);
        const name = this.admit(request.model, task);
        const shouldRewrite = this.shouldRewrite(name, task, request.rewritePrompt);
        Object.assign(record, { model: name, speed: request.speed, sources: request.images.length });
        const place = this.deps.registry.images.enter();
        this.deps.idleSweeper?.beginRequest();
        try {
          const send = (type: string, data: object): void => {
            if (streaming && !res.destroyed) writeSSEEvent(res, type, data);
          };
          if (request.stream) {
            beginSSE(res);
            streaming = true;
          }
          const finished = await this.run(name, task, request, shouldRewrite, place, signal, {
            status: (status, meta) =>
              send('image_generation.status', {
                status,
                ...(meta?.width !== undefined ? { width: meta.width } : {}),
                ...(meta?.height !== undefined ? { height: meta.height } : {}),
                ...(meta?.revisedPrompt !== undefined ? { revised_prompt: meta.revisedPrompt } : {}),
              }),
            ...(streaming
              ? {
                  step: ({ step, total, preview, previewWidth, previewHeight }) =>
                    send('image_generation.step', {
                      step,
                      total_steps: total,
                      ...(preview === undefined || previewWidth === undefined || previewHeight === undefined
                        ? {}
                        : {
                            preview_b64: preview.toString('base64'),
                            preview_width: previewWidth,
                            preview_height: previewHeight,
                          }),
                    }),
                }
              : {}),
          });
          const { width, height, steps } = finished.result;
          Object.assign(record, { state: 'completed', width, height, steps, timings: timingsOf(finished) });
          this.finish(res, finished, streaming);
        } finally {
          place.leave();
          this.deps.idleSweeper?.endRequest();
        }
      } catch (error) {
        const failure = imageError(signal.aborted ? signal.reason : error);
        record.state = signal.aborted ? 'cancelled' : 'error';
        record.errorCode = failure.code;
        if (streaming) {
          if (!res.destroyed) {
            writeSSEEvent(res, 'error', { error: { code: failure.code, message: failure.message } });
            endSSE(res);
          }
        } else this.fail(res, failure);
      } finally {
        req.off('aborted', disconnect);
        res.off('close', disconnect);
        res.off('error', disconnect);
        this.active.delete(controller);
      }
    });
    this.active.set(controller, operation);
    await operation;
  }

  /** The image model `name` names, when it is here and does `task`. */
  private admit(name: string, task: ImageTask): ImageModelName {
    const { registry, listModels, resolveImageModel } = this.deps;
    const rows = listModels?.() ?? registry.list().map((entry) => ({ ...entry, object: 'model' as const }));
    const row = rows.find((item) => item.id === name);
    if (row === undefined) throw new ImageError('model_not_found', modelNotFoundText(name, listModels), 404);
    const known = imageTasksOf(name);
    if (known.length === 0) throw new ImageError('model_capability_mismatch', 'This model does not make pictures');
    const rawTasks = 'capabilities' in row && isRecord(row.capabilities) ? row.capabilities.tasks : undefined;
    const advertised = Array.isArray(rawTasks)
      ? rawTasks.filter((item): item is ImageTask => item === 'create' || item === 'edit')
      : known;
    if (!imageSupportsTask(name, task) || !advertised.includes(task))
      throw new ImageError(
        'model_capability_mismatch',
        task === 'edit' ? 'This model makes pictures from words only' : 'This model needs a picture to change',
      );
    if (resolveImageModel === undefined && registry.images.resident?.name !== name)
      throw new ImageError('model_unavailable', 'This server cannot load image models', 503);
    return name as ImageModelName;
  }

  private shouldRewrite(name: ImageModelName, task: ImageTask, requested: boolean | undefined): boolean {
    if (requested === false) return false;
    const { registry, hasPromptRewriter, resolvePromptRewriter, rewritePrompt } = this.deps;
    const hasSeam =
      rewritePrompt !== undefined ||
      resolvePromptRewriter !== undefined ||
      registry.images.holdsPromptRewriter(name, task);
    const installed = hasPromptRewriter !== undefined ? hasPromptRewriter(name, task) : hasSeam;
    if (requested === true) {
      if (!hasSeam || !installed) {
        throw new ImageError(
          'prompt_rewriter_unavailable',
          'Prompt rewriter weights are not installed for this task.',
          400,
        );
      }
      return true;
    }
    return hasSeam && installed;
  }

  private async runPromptRewrite(
    name: ImageModelName,
    task: ImageTask,
    request: ImageRequest,
    signal: AbortSignal,
    progress: Progress,
  ): Promise<RewritePromptResult> {
    const { registry, coordinator, resolvePromptRewriter, rewritePrompt } = this.deps;
    signal.throwIfAborted();
    progress.status('rewriting');
    if (rewritePrompt !== undefined) {
      const result = await rewritePrompt({
        model: name,
        task,
        prompt: request.prompt,
        images: request.images,
        signal,
      });
      signal.throwIfAborted();
      return result;
    }
    let disposeAfterRewrite = false;
    try {
      for (let loads = 0; ;) {
        if (!registry.images.holdsWarmPromptRewriter(name, task)) {
          if (resolvePromptRewriter === undefined) {
            if (!registry.images.holdsPromptRewriter(name, task)) {
              throw new ImageError('model_unavailable', 'Another model took the memory. Try again.', 503);
            }
          } else {
            if (loads === MAX_LOADS_PER_RUN) {
              throw new ImageError('model_unavailable', 'Another model took the memory. Try again.', 503);
            }
            loads += 1;
            try {
              await coordinator.withModelLoad(
                async () => {
                  this.loads += 1;
                  try {
                    await resolvePromptRewriter(name, task);
                  } finally {
                    this.loads -= 1;
                  }
                },
                `${name} prompt rewriter`,
                signal,
              );
            } catch (error) {
              signal.throwIfAborted();
              if (error instanceof ImageError || isGpuOutOfMemory(error)) throw error;
              throw new ImageError('model_load_failed', textOf(error), 500);
            }
          }
        }
        try {
          const outcome = await coordinator.withInference(async () => {
            signal.throwIfAborted();
            const resident = registry.images.getPromptRewriter(task);
            if (resident === null || resident.model !== name) return undefined;
            if (resident.coResident && resident.isFresh !== undefined && !resident.isFresh()) return undefined;
            disposeAfterRewrite = !resident.coResident;
            registry.images.touchPromptRewriter(task);
            return await resident.rewriter.rewrite({
              prompt: request.prompt,
              ...(task === 'edit' ? { images: request.images } : {}),
              signal,
            });
          }, signal);
          if (outcome !== undefined) {
            signal.throwIfAborted();
            return outcome;
          }
          if (resolvePromptRewriter === undefined) {
            throw new ImageError('model_unavailable', 'Another model took the memory. Try again.', 503);
          }
        } catch (error) {
          if (!signal.aborted && isGpuOutOfMemory(error))
            await coordinator.withWeightRelease(() => registry.images.disposeAll());
          throw error;
        }
      }
    } finally {
      const resident = registry.images.getPromptRewriter(task);
      if (resident !== null && !resident.coResident && (disposeAfterRewrite || resident.model === name)) {
        await coordinator.withWeightRelease(async () => {
          const current = registry.images.getPromptRewriter(task);
          if (current !== null && !current.coResident && (disposeAfterRewrite || current.model === name)) {
            await registry.images.disposePromptRewriter(task);
          }
        });
      }
    }
  }

  private async run(
    name: ImageModelName,
    task: ImageTask,
    request: ImageRequest,
    shouldRewrite: boolean,
    place: { waits: boolean; turn(signal: AbortSignal): Promise<void> },
    signal: AbortSignal,
    progress: Progress,
  ): Promise<Finished> {
    const { registry, coordinator, resolveImageModel, hasDiffusionHeadroom, reclaimDiffusionHeadroom } = this.deps;
    const { speed } = request;
    if (place.waits) progress.status('waiting');
    await place.turn(signal);

    let effectivePrompt = request.prompt;
    let width = request.width;
    let height = request.height;
    const editSourceDimensions =
      task === 'edit' && request.autoSize
        ? request.images.map((buf) => readImageDimensions(buf) ?? { width: 0, height: 0 })
        : undefined;
    if (request.autoSize) {
      const fallbackResolution = request.targetResolution ?? 1024;
      if (task === 'create') {
        width = fallbackResolution;
        height = fallbackResolution;
      } else if (editSourceDimensions !== undefined) {
        const lastSource = editSourceDimensions.at(-1);
        if (lastSource !== undefined && lastSource.width > 0 && lastSource.height > 0) {
          const fallback = calculateDimensions(
            fallbackResolution * fallbackResolution,
            lastSource.width / lastSource.height,
          );
          width = fallback.width;
          height = fallback.height;
        }
      }
    }
    let revisedPrompt: string | undefined;
    let rewriteMs: number | undefined;

    if (shouldRewrite) {
      const autoRewrite = request.rewritePrompt === undefined;
      try {
        const rewrite = await this.runPromptRewrite(name, task, request, signal, progress);
        signal.throwIfAborted();
        if (!rewrite.parseOk || rewrite.rewrittenPrompt.trim() === '') {
          throw new ImageError(
            'prompt_rewrite_failed',
            'Prompt rewriter did not return a valid structured prompt.',
            500,
          );
        }
        effectivePrompt = rewrite.rewrittenPrompt;
        revisedPrompt = rewrite.rewrittenPrompt;
        rewriteMs = rewrite.durationMs;
        if (request.autoSize) {
          const resolvedSize = resolveRewriteSize({
            whRatio: rewrite.whRatio,
            ratioFollow: rewrite.ratioFollow,
            ...(editSourceDimensions !== undefined ? { sourceDimensions: editSourceDimensions } : {}),
            targetResolution: request.targetResolution ?? 1024,
          });
          if (resolvedSize !== undefined) {
            width = resolvedSize.width;
            height = resolvedSize.height;
          }
        }
      } catch (error) {
        if (!autoRewrite || signal.aborted || isAbortError(error)) throw error;
        console.warn(
          `[server] automatic prompt rewrite failed for ${name} (${task}); falling back to raw prompt:`,
          error,
        );
      }
    }

    if (
      hasDiffusionHeadroom !== undefined &&
      registry.images.holds(name, speed, task) &&
      registry.images.promptRewriters.length > 0 &&
      !hasDiffusionHeadroom()
    ) {
      signal.throwIfAborted();
      await coordinator.withWeightRelease(async () => {
        if (signal.aborted || !registry.images.holds(name, speed, task)) return;
        if (reclaimDiffusionHeadroom !== undefined) {
          await reclaimDiffusionHeadroom(signal);
          return;
        }
        while (!signal.aborted && registry.images.promptRewriters.length > 0 && !hasDiffusionHeadroom()) {
          const oldest = registry.images.promptRewriters[0]!;
          await registry.images.disposePromptRewriter(oldest.task);
        }
      });
      signal.throwIfAborted();
    }

    const started = performance.now();
    for (let loads = 0; ; loads += 1) {
      if (!registry.images.holds(name, speed, task)) {
        if (loads === MAX_LOADS_PER_RUN || resolveImageModel === undefined)
          throw new ImageError('model_unavailable', 'Another model took the memory. Try again.', 503);
        try {
          await coordinator.withModelLoad(
            async () => {
              progress.status('loading');
              this.loads += 1;
              try {
                await resolveImageModel(name, speed);
              } finally {
                this.loads -= 1;
              }
            },
            name,
            signal,
          );
        } catch (error) {
          signal.throwIfAborted();
          if (error instanceof ImageError || isGpuOutOfMemory(error)) throw error;
          throw new ImageError('model_load_failed', textOf(error), 500);
        }
      }
      const loadMs = performance.now() - started;
      try {
        const result = await coordinator.withInference(async () => {
          signal.throwIfAborted();
          const { resident } = registry.images;
          if (resident === null || !registry.images.holds(name, speed)) return undefined;
          if (!resident.tasks.includes(task))
            throw new ImageError(
              'model_capability_mismatch',
              task === 'edit' ? 'This model makes pictures from words only' : 'This model needs a picture to change',
            );
          const encodingMeta = {
            ...(width !== undefined && height !== undefined ? { width, height } : {}),
            ...(revisedPrompt !== undefined ? { revisedPrompt } : {}),
          };
          progress.status('encoding', Object.keys(encodingMeta).length > 0 ? encodingMeta : undefined);
          const hasNegative = request.negativePrompt !== undefined && request.negativePrompt.trim() !== '';
          const options = {
            prompt: effectivePrompt,
            steps: IMAGE_STEPS[task][speed],
            ...(hasNegative ? { negativePrompt: request.negativePrompt, trueCfgScale: 4.0 } : {}),
            ...(width === undefined ? {} : { width, height: height! }),
            ...(request.seed === undefined ? {} : { seed: request.seed }),
          };
          // Omit `onStep` for non-streaming requests so the native pipeline skips per-step VAE preview decodes.
          const control = (
            request.stream && progress.step !== undefined ? { signal, onStep: progress.step } : { signal }
          ) as ImageRunControl;
          return task === 'edit'
            ? await resident.pipeline.edit({ ...options, images: request.images }, control)
            : await resident.pipeline.generate(options, control);
        }, signal);
        if (result !== undefined)
          return {
            result,
            speed,
            model: name,
            loadMs,
            ...(revisedPrompt !== undefined ? { revisedPrompt } : {}),
            ...(rewriteMs !== undefined ? { rewriteMs } : {}),
          };
      } catch (error) {
        // A command that ran out of memory leaves arrays the next run cannot trust.
        if (!signal.aborted && isGpuOutOfMemory(error))
          await coordinator.withWeightRelease(() => registry.images.disposeAll());
        throw error;
      }
    }
  }

  private finish(res: ServerResponse, finished: Finished, streaming: boolean): void {
    const { result, speed, model, revisedPrompt } = finished;
    const about = {
      width: result.width,
      height: result.height,
      seed: result.seed,
      steps: result.steps,
      speed,
      model,
      ...(revisedPrompt !== undefined ? { revised_prompt: revisedPrompt } : {}),
      timings: timingsOf(finished),
    };
    const image = {
      b64_json: result.png.toString('base64'),
      thumbnail_b64: result.thumbnail.toString('base64'),
      ...(revisedPrompt !== undefined ? { revised_prompt: revisedPrompt } : {}),
    };
    if (streaming) {
      if (res.destroyed) return;
      writeSSEEvent(res, 'image_generation.completed', { ...image, ...about });
      endSSE(res);
    } else this.json(res, { created: Math.floor(Date.now() / 1000), data: [image], ...about });
  }

  /** Stops every run and waits for it; then frees the pipeline and any resident prompt rewriter. */
  close(): Promise<void> {
    this.closing = true;
    return (this.closePromise ??= (async () => {
      for (const controller of this.active.keys())
        controller.abort(new ImageError('server_shutdown', 'The engine stops', 503));
      await Promise.allSettled(this.active.values());
      const { registry, coordinator } = this.deps;
      if (registry.images.resident !== null || registry.images.promptRewriter !== null)
        await coordinator.withModelLoad(() => registry.images.disposeAll(), 'image shutdown');
    })());
  }

  private json(res: ServerResponse, body: object): void {
    if (res.destroyed || res.writableEnded) return;
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(body));
  }

  private fail(res: ServerResponse, error: ImageError): void {
    if (res.destroyed || res.writableEnded) return;
    if (error.status === 429 || error.status === 503) res.setHeader('Retry-After', '1');
    res.writeHead(error.status, { 'Content-Type': 'application/json', Connection: 'close' });
    res.end(
      JSON.stringify({
        error: {
          code: error.code,
          message: error.message,
          type: error.status < 500 ? 'invalid_request_error' : 'server_error',
        },
      }),
    );
  }
}

function readJson(req: IncomingMessage, signal: AbortSignal, maxBytes: number): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let bytes = 0;
    const cleanup = (): void => {
      req.off('data', data);
      req.off('end', end);
      req.off('error', fail);
      signal.removeEventListener('abort', abort);
    };
    const fail = (error: unknown): void => {
      cleanup();
      req.pause();
      reject(error as Error);
    };
    const abort = (): void => fail(signal.reason);
    const data = (chunk: Buffer): void => {
      bytes += chunk.length;
      if (bytes > maxBytes) fail(new ImageError('input_too_large', 'Request body too large', 413));
      else chunks.push(chunk);
    };
    const end = (): void => {
      cleanup();
      try {
        resolve(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks))));
      } catch {
        reject(new ImageError('invalid_request', 'Invalid JSON request'));
      }
    };
    req.on('data', data);
    req.on('end', end);
    req.on('error', fail);
    signal.addEventListener('abort', abort, { once: true });
    if (signal.aborted) abort();
  });
}
