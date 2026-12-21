/**
 * The engine's `/v1/images/*` over loopback `node:http`, with the address and token of
 * `~/.mlx-node/desktop/inference.json`. Addon-free, as everything in the Control Panel process.
 */

import { Agent, request as httpRequest, type ClientRequest, type IncomingMessage } from 'node:http';

import type { InferenceEndpoint } from '../chat/agent/endpoint.js';
import { engineUrl } from '../chat/agent/select-model.js';
import { SseReader } from './sse.js';
import type { ImageSpeed, ImageTask } from './types.js';

/** Above the base64 of the largest picture the engine makes (4096 x 4096). */
const MAX_EVENT_BYTES = 256 * 1024 * 1024;
const MAX_SHORT_BODY_BYTES = 64 * 1024;

/** Why a picture was not made: the engine's own code, or one of this app's. */
export class ImageRunError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
    this.name = 'ImageRunError';
  }
}

export interface DrawRequest {
  task: ImageTask;
  model: string;
  prompt: string;
  negativePrompt?: string;
  size?: { width: number; height: number };
  autoSize?: boolean;
  speed: ImageSpeed;
  seed: number;
  rewritePrompt?: boolean;
  targetResolution?: 1024 | 2048;
  /** The pictures of an edit, in order. */
  images: Buffer[];
}

export type DrawProgress =
  | {
      type: 'status';
      status: 'waiting' | 'loading' | 'rewriting' | 'encoding';
      width?: number;
      height?: number;
      rewrittenPrompt?: string;
    }
  | {
      type: 'step';
      step: number;
      totalSteps: number;
      preview: { dataUrl: string; width: number; height: number } | null;
    };

export interface DrawnPicture {
  png: Buffer;
  thumbnail: Buffer | null;
  width: number;
  height: number;
  seed: number;
  steps: number;
  rewrittenPrompt?: string;
  /** The engine's own times; null when it gives none. */
  timings: { encodeMs: number; denoiseMs: number; decodeMs: number; rewriteMs?: number } | null;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value);

const isCount = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;

const isTime = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0;

function parse(text: string): Record<string, unknown> | null {
  try {
    const value = JSON.parse(text) as unknown;
    return isRecord(value) ? value : null;
  } catch {
    return null;
  }
}

/** The `{ error: { code, message } }` of a refusal. */
function errorOf(body: Record<string, unknown> | null, fallback: string): ImageRunError {
  const error = body !== null && isRecord(body.error) ? body.error : {};
  const code = typeof error.code === 'string' && error.code !== '' ? error.code : 'image_generation_failed';
  const message = typeof error.message === 'string' && error.message !== '' ? error.message : fallback;
  return new ImageRunError(code, message);
}

function readStep(event: Record<string, unknown>): DrawProgress | null {
  if (!isCount(event.step) || !isCount(event.total_steps) || event.total_steps === 0) return null;
  const { preview_b64: data, preview_width: width, preview_height: height } = event;
  const preview =
    typeof data === 'string' && data !== '' && isCount(width) && isCount(height)
      ? { dataUrl: `data:image/jpeg;base64,${data}`, width, height }
      : null;
  return { type: 'step', step: Math.min(event.step, event.total_steps), totalSteps: event.total_steps, preview };
}

function readPicture(event: Record<string, unknown>): DrawnPicture | null {
  const {
    b64_json: png,
    thumbnail_b64: thumbnail,
    width,
    height,
    seed,
    steps,
    timings,
    revised_prompt: revised,
  } = event;
  if (typeof png !== 'string' || png === '') return null;
  if (!isCount(width) || !isCount(height) || !isCount(seed) || !isCount(steps)) return null;
  const times = isRecord(timings) ? timings : {};
  const { encode_ms: encodeMs, denoise_ms: denoiseMs, decode_ms: decodeMs, rewrite_ms: rewriteMs } = times;
  return {
    png: Buffer.from(png, 'base64'),
    thumbnail: typeof thumbnail === 'string' && thumbnail !== '' ? Buffer.from(thumbnail, 'base64') : null,
    width,
    height,
    seed,
    steps,
    ...(typeof revised === 'string' && revised !== '' ? { rewrittenPrompt: revised } : {}),
    timings:
      isTime(encodeMs) && isTime(denoiseMs) && isTime(decodeMs)
        ? { encodeMs, denoiseMs, decodeMs, ...(isTime(rewriteMs) ? { rewriteMs } : {}) }
        : null,
  };
}

/** The JSON body in pieces, so the base64 of 256 MiB of pictures is never one string. */
function bodyPieces(request: DrawRequest): Buffer[] {
  const head = JSON.stringify({
    model: request.model,
    prompt: request.prompt,
    ...(request.negativePrompt !== undefined ? { negative_prompt: request.negativePrompt } : {}),
    ...(request.size !== undefined
      ? { size: `${request.size.width}x${request.size.height}` }
      : request.autoSize === true
        ? { size: 'auto' }
        : {}),
    ...(request.rewritePrompt !== undefined ? { rewrite_prompt: request.rewritePrompt } : {}),
    ...(request.targetResolution !== undefined ? { target_resolution: request.targetResolution } : {}),
    speed: request.speed,
    seed: request.seed,
    stream: true,
  });
  if (request.images.length === 0) return [Buffer.from(head)];
  const pieces = [Buffer.from(`${head.slice(0, -1)},"images":[`)];
  request.images.forEach((image, index) => {
    pieces.push(Buffer.from(`${index === 0 ? '' : ','}{"b64_json":"`));
    pieces.push(Buffer.from(image.toString('base64'), 'latin1'));
    pieces.push(Buffer.from('"}'));
  });
  pieces.push(Buffer.from(']}'));
  return pieces;
}

/** Loopback keep-alive agent for short engine probes (`/v1/images/state`). Callers must `destroy()` on close. */
export function createEngineAgent(): Agent {
  return new Agent({
    keepAlive: true,
    keepAliveMsecs: 1_000,
    maxSockets: 4,
    maxFreeSockets: 2,
  });
}

const STOPPED = new ImageRunError('engine_stopped', 'The engine stopped before the picture was done.');

/**
 * Draws one picture and answers it. Rejects with an {@link ImageRunError}, or with the signal's reason once it is
 * aborted: the connection is closed then, and the engine stops before its next step.
 */
export function drawPicture(
  endpoint: InferenceEndpoint,
  request: DrawRequest,
  options: { signal: AbortSignal; onProgress: (progress: DrawProgress) => void },
): Promise<DrawnPicture> {
  const { signal, onProgress } = options;
  const url = engineUrl(endpoint.url, request.task === 'edit' ? '/v1/images/edits' : '/v1/images/generations');
  return new Promise<DrawnPicture>((resolve, reject) => {
    signal.throwIfAborted();
    if (url === null) throw new ImageRunError('engine_off', 'The engine is not running.');
    const pieces = bodyPieces(request);
    let settled = false;
    let req: ClientRequest | null = null;
    const settle = (end: () => void): void => {
      if (settled) return;
      settled = true;
      signal.removeEventListener('abort', onAbort);
      req?.destroy();
      end();
    };
    const fail = (error: unknown): void => settle(() => reject(error as Error));
    const onAbort = (): void => fail(signal.reason);
    signal.addEventListener('abort', onAbort, { once: true });

    const onEvent = (data: string): void => {
      const event = parse(data);
      if (event === null) return;
      switch (event.type) {
        case 'image_generation.status':
          if (
            event.status === 'waiting' ||
            event.status === 'loading' ||
            event.status === 'rewriting' ||
            event.status === 'encoding'
          ) {
            const width = isCount(event.width) && event.width > 0 ? event.width : undefined;
            const height = isCount(event.height) && event.height > 0 ? event.height : undefined;
            const rewrittenPrompt =
              typeof event.revised_prompt === 'string' && event.revised_prompt !== ''
                ? event.revised_prompt
                : undefined;
            onProgress({
              type: 'status',
              status: event.status,
              ...(width !== undefined && height !== undefined ? { width, height } : {}),
              ...(rewrittenPrompt !== undefined ? { rewrittenPrompt } : {}),
            });
          }
          return;
        case 'image_generation.step': {
          const step = readStep(event);
          if (step !== null) onProgress(step);
          return;
        }
        case 'image_generation.completed': {
          const picture = readPicture(event);
          if (picture === null) fail(new ImageRunError('bad_answer', 'The engine gave a picture the app cannot read.'));
          else settle(() => resolve(picture));
          return;
        }
        case 'error':
          fail(errorOf(event, 'The engine could not draw this picture.'));
      }
    };

    // Long-lived SSE stream: dedicated socket so abort/completion tears down immediately without tainting a pool.
    req = httpRequest(url, {
      method: 'POST',
      agent: false,
      headers: {
        'x-api-key': endpoint.token,
        'content-type': 'application/json',
        'content-length': pieces.reduce((sum, piece) => sum + piece.length, 0),
      },
    });
    req.on('response', (res: IncomingMessage) => {
      res.on('error', () => fail(STOPPED));
      if (res.statusCode !== 200) {
        readShortBody(res, (text) => fail(errorOf(parse(text), 'The engine refused this picture.')));
        return;
      }
      const reader = new SseReader(MAX_EVENT_BYTES);
      res.on('data', (chunk: Buffer) => {
        if (settled) return;
        try {
          for (const data of reader.push(chunk)) {
            if (settled) return;
            onEvent(data);
          }
        } catch (error) {
          fail(new ImageRunError('bad_answer', error instanceof Error ? error.message : String(error)));
        }
      });
      res.on('close', () => fail(STOPPED));
    });
    req.on('error', (error: NodeJS.ErrnoException) => {
      fail(error.code === 'ECONNREFUSED' ? new ImageRunError('engine_off', 'The engine is not running.') : STOPPED);
    });
    for (const piece of pieces) req.write(piece);
    req.end();
  });
}

/** Calls `done` once, with at most {@link MAX_SHORT_BODY_BYTES} of the body. */
function readShortBody(res: IncomingMessage, done: (text: string, endedCleanly: boolean) => void): void {
  const chunks: Buffer[] = [];
  let bytes = 0;
  res.on('data', (chunk: Buffer) => {
    bytes += chunk.length;
    if (bytes <= MAX_SHORT_BODY_BYTES) chunks.push(chunk);
  });
  let ended = false;
  const finish = (endedCleanly: boolean): void => {
    if (ended) return;
    ended = true;
    done(Buffer.concat(chunks).toString('utf8'), endedCleanly);
  };
  res.on('end', () => finish(true));
  res.on('close', () => finish(false));
}

/** One short JSON call; null when the engine does not answer it well in `maxMs`. */
function call(
  endpoint: InferenceEndpoint,
  method: 'GET' | 'POST',
  path: string,
  maxMs: number,
  agent?: Agent,
): Promise<Record<string, unknown> | null> {
  const url = engineUrl(endpoint.url, path);
  if (url === null) return Promise.resolve(null);
  const deadline = Date.now() + maxMs;
  const attempt = (canRetryStaleSocket: boolean): Promise<Record<string, unknown> | null> =>
    new Promise((resolve) => {
      const remainingMs = Math.max(1, deadline - Date.now());
      let settled = false;
      let gotResponse = false;
      const req = httpRequest(url, { method, agent: agent ?? false, headers: { 'x-api-key': endpoint.token } });
      const finish = (value: Record<string, unknown> | null, keepSocket: boolean): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (!keepSocket || agent === undefined) req.destroy();
        resolve(value);
      };
      const timer = setTimeout(() => finish(null, false), remainingMs);
      req.on('error', () => {
        // A pooled keep-alive socket may have just been closed by the server's idle timeout;
        // retry idempotent GET once on a fresh socket within the remaining deadline.
        if (!settled && !gotResponse && canRetryStaleSocket && req.reusedSocket && Date.now() < deadline) {
          settled = true;
          clearTimeout(timer);
          req.destroy();
          resolve(attempt(false));
          return;
        }
        finish(null, false);
      });
      req.on('response', (res: IncomingMessage) => {
        gotResponse = true;
        res.on('error', () => finish(null, false));
        readShortBody(res, (text, endedCleanly) => finish(res.statusCode === 200 ? parse(text) : null, endedCleanly));
      });
      req.end();
    });
  return attempt(agent !== undefined && method === 'GET');
}

export interface ResidentPromptRewriter {
  model: string;
  task: ImageTask;
}

export interface ResidentImageState {
  model: string | null;
  /** Tasks the loaded pipeline actually serves (e.g. `['create']` on projector fallback); null when unreported. */
  tasks: ImageTask[] | null;
  /** Identity stamp of a projector that failed native load during create-only fallback; null otherwise. */
  failedProjector: string | null;
  /** Resident prompt rewriter currently loaded in memory; null when none or unreported. */
  promptRewriter: ResidentPromptRewriter | null;
}

/** The picture model or prompt rewriter in the engine's memory; null when none is, or the engine does not say. */
export async function residentImageModel(
  endpoint: InferenceEndpoint,
  maxMs: number,
  agent?: Agent,
): Promise<ResidentImageState | null> {
  const body = await call(endpoint, 'GET', '/v1/images/state', maxMs, agent);
  if (body === null) return null;
  const resident = isRecord(body.resident) && typeof body.resident.model === 'string' ? body.resident : null;
  const rawRewriter = isRecord(body.prompt_rewriter) ? body.prompt_rewriter : null;
  const promptRewriter: ResidentPromptRewriter | null =
    rawRewriter !== null &&
    typeof rawRewriter.model === 'string' &&
    (rawRewriter.task === 'create' || rawRewriter.task === 'edit')
      ? { model: rawRewriter.model, task: rawRewriter.task }
      : null;
  if (resident === null && promptRewriter === null) return null;
  const tasks =
    resident !== null && Array.isArray(resident.tasks)
      ? resident.tasks.filter((task): task is ImageTask => task === 'create' || task === 'edit')
      : null;
  const failedProjector =
    resident !== null && typeof resident.failed_projector === 'string' ? resident.failed_projector : null;
  return {
    model: resident === null ? null : (resident.model as string),
    tasks,
    failedProjector,
    promptRewriter,
  };
}

/** Frees the picture model. Null when the engine did not do it in time. */
export async function unloadImageModel(endpoint: InferenceEndpoint, maxMs: number): Promise<string[] | null> {
  const unloaded = (await call(endpoint, 'POST', '/v1/images/unload', maxMs))?.unloaded;
  return Array.isArray(unloaded) ? unloaded.filter((name): name is string => typeof name === 'string') : null;
}
