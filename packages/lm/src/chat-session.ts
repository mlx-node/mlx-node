/**
 * Generic server-side chat session wrapper.
 *
 * `ChatSession<M>` is the cross-model chat-session wrapper. It works
 * against any model that exposes the uniform chat-session NAPI
 * surface — `chatSessionStart`,
 * `chatSessionContinue`, `chatSessionContinueTool`, and their
 * streaming variants plus `resetCaches`. See `SessionCapableModel`
 * below.
 *
 * Design notes:
 *
 *   - The session tracks its own `ChatMessage[]` history on the
 *     TypeScript side and passes the complete structured transcript
 *     on every turn. Native code renders that transcript with the
 *     checkpoint-provided chat template, verifies the completed history
 *     against the committed cache, and appends the template-authored suffix
 *     to the exact cached token IDs. Incompatible or edited history cold
 *     replays the complete render.
 *
 *   - An image hash (`lastImagesKey`) tracks the images bound to the
 *     current cache. A `send()` call whose image set has changed
 *     (different bytes or different ordering) triggers a full
 *     restart: release this session's native cache owner → push the new user
 *     message (with images) to history → `chatSessionStart(history)`. Native
 *     models without owner-scoped release retain the exclusive-model
 *     `resetCaches()` fallback.
 *
 *   - Text-only `send()` on turn >= 1 still gets incremental prefill
 *     on a token-prefix hit. Prompt structure is never reconstructed
 *     from Rust string literals.
 *
 *   - `sendToolResult` dispatches `chatSessionContinueTool` for text-only
 *     tool results and routes image-bearing tool results through the full
 *     start/replay path so attached images are never dropped. The session enforces
 *     a strict unresolved-ok-tool-call contract at runtime, driven by
 *     `unresolvedOkToolCallCount` (derived from `ChatResult.toolCalls`
 *     after each turn via `countOkToolCalls` /
 *     `computeTrailingAssistantUnresolvedToolCallCount`):
 *
 *       * `null` — the trailing assistant turn has no outstanding ok
 *         tool call. Plain `send()` / `sendStream()` are the only
 *         valid entry points; `sendToolResult*()` throws because
 *         there is nothing for the result to resolve.
 *       * `1` — exactly one outstanding ok tool call. Plain `send()` /
 *         `sendStream()` throw (they would orphan the call);
 *         `sendToolResult*()` is the sole valid forward step and
 *         dispatches the tool result through the native session.
 *       * `>1` — a multi-tool-call fan-out that the chat-session API
 *         cannot progress incrementally (each `sendToolResult*` would
 *         re-open the assistant turn and weave new replies between
 *         the sibling results). Both `send()` / `sendStream()` and
 *         `sendToolResult*()` throw. The only valid recovery is
 *         `reset()` or `primeHistory()` + `startFromHistory*()` with
 *         a fully-resolved conversation — there is no "advance past
 *         the broken turn" path.
 *
 *   - `sawFinal` gates `turnCount` advance on the streaming path, so
 *     the session refuses to advance when the stream throws
 *     mid-decode or yields a final chunk with
 *     `finishReason: 'error'`.
 *
 *   - The `inFlight` guard rejects concurrent `send()` /
 *     `sendStream()` calls at the class level. The native side
 *     serializes cache mutation on a single worker thread, so a
 *     second in-flight call would race the first's cache-save step.
 *
 *   - **Cold-restart primitives.** `primeHistory()` plus
 *     `startFromHistory()` / `startFromHistoryStream()` let a caller
 *     seed a fresh session with an externally-reconstructed history
 *     (e.g. a server `ResponseStore` chain) and replay it through the
 *     native `chatSessionStart` path without going through `send()`.
 *     These are intended for server-side `SessionRegistry` cache-miss
 *     cold-start; normal usage stays on `send` / `sendStream` /
 *     `sendToolResult` / `reset`.
 *
 * ## Typical usage
 *
 * ```typescript
 * import { Qwen35Model, ChatSession } from '@mlx-node/lm';
 *
 * const model = await Qwen35Model.load('./models/qwen3.5-0.8b');
 * const session = new ChatSession(model, { system: 'Be concise.' });
 * const r1 = await session.send('Say hi in one word.');
 * const r2 = await session.send('Another word?');
 * await session.reset();
 * ```
 */
import { createHash, randomUUID } from 'node:crypto';

import * as core from '@mlx-node/core';
import type { ChatConfig, ChatMessage, ChatResult, ToolCall, ToolCallResult, ToolDefinition } from '@mlx-node/core';

import type { ChatStreamControl, ChatStreamEvent } from './stream.js';

export { getLoadedModelPath } from './model-path.js';
export type { ChatStreamControl, ChatStreamEvent };

/**
 * Typed prefix native media guards use when a history cannot be continued
 * from the held image/audio state. The session layer recognizes this exact
 * prefix and transparently replays the complete structured conversation.
 *
 * MUST stay byte-for-byte identical to the Rust constant
 * `IMAGE_CHANGE_RESTART_PREFIX` in
 * `crates/mlx-core/src/engine/cache.rs` — it is not exported across the
 * NAPI boundary, so the two literals are kept in sync by hand. The
 * native message starts with this prefix and is delivered as the
 * `Error.message`: on the sync path as a rejected promise, and on
 * the streaming path as a thrown error on the generator's first
 * iteration (the native worker-thread sink error is re-thrown by the
 * `packages/lm/src/stream.ts` bridge before any chunk is yielded).
 */
const IMAGE_CHANGE_RESTART_PREFIX = 'IMAGE_CHANGE_REQUIRES_SESSION_RESTART:';

/**
 * Default resolved by the native shared chat engine when `maxNewTokens` is
 * absent. Keep this in sync with `extract_chat_params()` in
 * `crates/mlx-core/src/engine/params.rs`.
 */
const NATIVE_DEFAULT_MAX_NEW_TOKENS = 2048;

/**
 * Model wrapper class names whose in-checkpoint MTP head must NOT be
 * auto-enabled. Fallback only: {@link mtpAutoDefaultAllowed}
 * prefers the native {@link SessionCapableModel.mtpAutoEnabled} getter in BOTH
 * directions whenever the binding exposes it.
 *
 * NemotronH ships a complete MTP head on every checkpoint, so
 * `hasMtpWeights()` is unconditionally `true`. Setting `enable_mtp` forces the
 * turn into the exclusive/barrier scheduler lane, which takes the session OUT
 * of continuous batching so concurrent sessions serialize; a streaming MTP turn
 * additionally has no flat-core streaming arm and falls back to paged AR — no
 * speculation and no batching. The BARRIER is the reason, not the head's speed:
 * MTP is roughly perf-neutral on this family, so an explicit per-session
 * `enableMtp: true` costs nothing. Drop the family from this set once an MTP
 * turn can share the continuous-batching lane.
 */
const MTP_AUTO_DEFAULT_SUPPRESSED_MODELS: ReadonlySet<string> = new Set(['NemotronHModel']);

/**
 * Whether an MTP-capable model wants `enableMtp` on for a caller who set
 * nothing. `mtpAutoEnabled()` is authoritative in both directions when
 * present; otherwise {@link MTP_AUTO_DEFAULT_SUPPRESSED_MODELS} is matched
 * along the prototype CHAIN rather than by a bare `constructor.name`, so it
 * still fires through the `makeStreamingModel` wrapper subclass that
 * `@mlx-node/lm` actually hands to `ChatSession`.
 *
 * Exported for model wrappers that hide the inner prototype chain (the
 * server's per-turn tracer): they forward this verdict for the model they
 * wrap instead of letting the fallback see only their own class.
 */
export function mtpAutoDefaultAllowed(model: SessionCapableModel): boolean {
  if (typeof model.mtpAutoEnabled === 'function') {
    return model.mtpAutoEnabled();
  }
  for (
    let proto: object | null = Object.getPrototypeOf(model) as object | null;
    proto !== null;
    proto = Object.getPrototypeOf(proto) as object | null
  ) {
    const name = (proto as { constructor?: { name?: string } }).constructor?.name;
    if (name !== undefined && MTP_AUTO_DEFAULT_SUPPRESSED_MODELS.has(name)) {
      return false;
    }
  }
  return true;
}

/**
 * Stable, provider-neutral error raised before native inference when a
 * rendered prompt cannot fit in the model's physically available hot KV
 * window. The marker is intentionally the canonical string agent-side
 * overflow recovery recognizes, so managed agent sessions compact and retry while
 * stateless HTTP callers receive a clean request error instead of a native
 * `BlockAllocator exhausted` failure.
 */
export class ContextCapacityError extends Error {
  readonly code = 'context_length_exceeded';

  constructor(
    readonly promptTokens: number,
    readonly effectiveWindowTokens: number,
    maxPromptTokens?: number,
  ) {
    super(
      `context_length_exceeded: rendered prompt uses ${promptTokens} tokens, ` +
        `but this model currently has capacity for ${effectiveWindowTokens} tokens` +
        (maxPromptTokens === undefined ? '' : ` (at most ${maxPromptTokens} prompt tokens)`),
    );
    this.name = 'ContextCapacityError';
  }
}

/** Recognize both the typed JS preflight and the native hard backstop. */
export function isContextCapacityError(error: unknown): boolean {
  return (
    error instanceof ContextCapacityError ||
    (error instanceof Error && error.message.startsWith('context_length_exceeded:'))
  );
}

/** Structured prefix shared with Rust vision decode/validation errors. */
export const IMAGE_PROCESSING_ERROR_PREFIX = 'image_processing_error:';

/**
 * Deterministic request error raised when an input image is corrupt, truncated,
 * empty, oversized, or in an unsupported format (e.g. BMP, TIFF, HEIC).
 */
export class ImageProcessingError extends Error {
  readonly code = 'image_processing_error';

  constructor(detail = 'Could not process image') {
    super(detail.startsWith(IMAGE_PROCESSING_ERROR_PREFIX) ? detail : `${IMAGE_PROCESSING_ERROR_PREFIX} ${detail}`);
    this.name = 'ImageProcessingError';
  }
}

/** Recognize both the typed JS preflight and native image decode failures. */
export function isImageProcessingError(error: unknown): boolean {
  return error instanceof ImageProcessingError || errorText(error).startsWith(IMAGE_PROCESSING_ERROR_PREFIX);
}

const MAX_IMAGE_BYTES = 32 * 1024 * 1024;
const MAX_IMAGE_PIXELS = 32_000_000;

function validatePngBytes(data: Uint8Array): boolean {
  if (data.byteLength < 33) return false;
  if (
    data[0] !== 0x89 ||
    data[1] !== 0x50 ||
    data[2] !== 0x4e ||
    data[3] !== 0x47 ||
    data[4] !== 0x0d ||
    data[5] !== 0x0a ||
    data[6] !== 0x1a ||
    data[7] !== 0x0a
  ) {
    return false;
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let pos = 8;
  let sawIhdr = false;
  let sawIdat = false;
  let sawIend = false;
  while (pos + 12 <= data.byteLength) {
    const chunkLen = view.getUint32(pos, false);
    const t0 = data[pos + 4]!;
    const t1 = data[pos + 5]!;
    const t2 = data[pos + 6]!;
    const t3 = data[pos + 7]!;
    const nextPos = pos + 12 + chunkLen;
    if (nextPos > data.byteLength) return false;
    if (!sawIhdr) {
      if (t0 !== 0x49 || t1 !== 0x48 || t2 !== 0x44 || t3 !== 0x52 || chunkLen !== 13) return false;
      const width = view.getUint32(pos + 8, false);
      const height = view.getUint32(pos + 12, false);
      if (width === 0 || height === 0 || width * height > MAX_IMAGE_PIXELS) return false;
      sawIhdr = true;
    } else if (t0 === 0x49 && t1 === 0x44 && t2 === 0x41 && t3 === 0x54) {
      sawIdat = true;
    } else if (t0 === 0x49 && t1 === 0x45 && t2 === 0x4e && t3 === 0x44) {
      if (chunkLen !== 0) return false;
      sawIend = true;
      break;
    }
    pos = nextPos;
  }
  return sawIhdr && sawIdat && sawIend;
}

function validateJpegBytes(data: Uint8Array): boolean {
  if (data.byteLength < 4 || data[0] !== 0xff || data[1] !== 0xd8 || data[2] !== 0xff) {
    return false;
  }
  let pos = 2;
  let sawSof = false;
  let sawSos = false;
  while (pos < data.byteLength) {
    if (data[pos] !== 0xff) return false;
    while (pos < data.byteLength && data[pos] === 0xff) pos++;
    if (pos >= data.byteLength) return false;
    const marker = data[pos++]!;
    if (marker === 0xd9) {
      return sawSof && sawSos;
    }
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) {
      continue;
    }
    if (pos + 2 > data.byteLength) return false;
    const segLen = (data[pos]! << 8) | data[pos + 1]!;
    if (segLen < 2 || pos + segLen > data.byteLength) return false;
    if (
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf)
    ) {
      if (segLen < 7) return false;
      const height = (data[pos + 3]! << 8) | data[pos + 4]!;
      const width = (data[pos + 5]! << 8) | data[pos + 6]!;
      if (width === 0 || height === 0 || width * height > MAX_IMAGE_PIXELS) return false;
      sawSof = true;
    }
    pos += segLen;
    if (marker === 0xda) {
      sawSos = true;
      let foundNextMarker = false;
      while (pos < data.byteLength) {
        if (data[pos] !== 0xff) {
          pos++;
          continue;
        }
        let next = pos + 1;
        while (next < data.byteLength && data[next] === 0xff) next++;
        if (next >= data.byteLength) return false;
        const code = data[next]!;
        if (code === 0x00 || (code >= 0xd0 && code <= 0xd7)) {
          pos = next + 1;
          continue;
        }
        pos = next - 1;
        foundNextMarker = true;
        break;
      }
      if (!foundNextMarker) return false;
    }
  }
  return false;
}

function validateGifBytes(data: Uint8Array): boolean {
  if (data.byteLength < 14) return false;
  if (
    data[0] !== 0x47 ||
    data[1] !== 0x49 ||
    data[2] !== 0x46 ||
    data[3] !== 0x38 ||
    (data[4] !== 0x37 && data[4] !== 0x39) ||
    data[5] !== 0x61
  ) {
    return false;
  }
  const width = data[6]! | (data[7]! << 8);
  const height = data[8]! | (data[9]! << 8);
  if (width === 0 || height === 0 || width * height > MAX_IMAGE_PIXELS) return false;
  return data[data.byteLength - 1] === 0x3b;
}

function validateWebpBytes(data: Uint8Array): boolean {
  if (data.byteLength < 20) return false;
  if (
    data[0] !== 0x52 ||
    data[1] !== 0x49 ||
    data[2] !== 0x46 ||
    data[3] !== 0x46 ||
    data[8] !== 0x57 ||
    data[9] !== 0x45 ||
    data[10] !== 0x42 ||
    data[11] !== 0x50
  ) {
    return false;
  }
  const riffSize = (data[4]! | (data[5]! << 8) | (data[6]! << 16) | (data[7]! << 24)) >>> 0;
  if (riffSize < 12 || 8 + riffSize > data.byteLength) return false;
  if (data[12] !== 0x56 || data[13] !== 0x50 || data[14] !== 0x38) return false;
  const variant = data[15]!;
  if (variant !== 0x20 && variant !== 0x4c && variant !== 0x58) return false;
  const chunkSize = (data[16]! | (data[17]! << 8) | (data[18]! << 16) | (data[19]! << 24)) >>> 0;
  return 20 + chunkSize <= data.byteLength;
}

function validateImageBytesFallback(data: Uint8Array): void {
  if (!(data instanceof Uint8Array) || data.byteLength === 0 || data.byteLength > MAX_IMAGE_BYTES) {
    throw new ImageProcessingError();
  }
  if (validatePngBytes(data) || validateJpegBytes(data) || validateGifBytes(data) || validateWebpBytes(data)) {
    return;
  }
  throw new ImageProcessingError();
}

/**
 * Preflight-validate every image attached to `messages` before committing HTTP
 * SSE headers or starting inference. Calls native `validateImageBytes` when
 * exposed by `@mlx-node/core`, falling back to strict pure-TS structural
 * validation for JPEG/PNG/GIF/WebP so corrupt, truncated, or unsupported
 * payloads (BMP, TIFF, HEIC, garbage) fail cleanly with `ImageProcessingError`.
 */
export function validateRequestImages(messages: readonly ChatMessage[], validator?: (data: Uint8Array) => void): void {
  const nativeValidate = (core as unknown as { validateImageBytes?: (data: Uint8Array) => void }).validateImageBytes;
  const validate = validator ?? nativeValidate ?? validateImageBytesFallback;
  for (const msg of messages) {
    if (!msg.images || msg.images.length === 0) continue;
    for (const img of msg.images) {
      try {
        validate(img);
      } catch (err) {
        if (err instanceof ImageProcessingError) throw err;
        throw new ImageProcessingError(err instanceof Error ? err.message : 'Could not process image');
      }
    }
  }
}

/** Options for {@link validateRequestImagesAsync}. */
export interface ValidateRequestImagesOptions {
  /**
   * Custom per-image validator (sync or async). Intended for tests; bypasses
   * the process-wide validated-image digest cache.
   */
  validator?: (data: Uint8Array) => void | Promise<void>;
  /**
   * Maximum number of images validated concurrently for this request (default 4).
   * Also capped by the process-wide shared concurrency gate
   * (`GLOBAL_IMAGE_VALIDATION_CONCURRENCY`) so concurrent HTTP requests cannot
   * oversubscribe libuv's worker pool or spike decoded-bitmap memory.
   */
  concurrency?: number;
  /**
   * Optional client-disconnect / cancellation signal. When aborted, queued
   * validation work is evicted from the shared concurrency queue before
   * creating native tasks and the returned promise rejects immediately.
   */
  signal?: AbortSignal;
}

const GLOBAL_IMAGE_VALIDATION_CONCURRENCY = 4;
const IMAGE_VALIDATION_DEFAULT_CONCURRENCY = 4;
const VALIDATED_IMAGE_CACHE_MAX_ENTRIES = 512;

function createImageValidationAbortError(signal?: AbortSignal): Error {
  const reason: unknown = signal?.reason;
  if (reason instanceof Error) return reason;
  const err = new Error(typeof reason === 'string' && reason.length > 0 ? reason : 'Image validation aborted');
  err.name = 'AbortError';
  return err;
}

interface ImageValidationSemaphoreWaiter {
  resolve: () => void;
  reject: (err: unknown) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  settled: boolean;
}

/**
 * Process-wide FIFO async semaphore bounding total concurrent image decodes
 * across all HTTP endpoints (`/v1/responses`, `/v1/messages`,
 * `/v1/messages/count_tokens`) and direct callers. Queued waiters support
 * immediate `AbortSignal` eviction so disconnected requests release their queue
 * position without creating native `Vec<u8>` copies or scheduling libuv work.
 */
class AsyncImageValidationSemaphore {
  private active = 0;
  private readonly queue: ImageValidationSemaphoreWaiter[] = [];

  constructor(private readonly maxConcurrent: number) {}

  acquire(signal?: AbortSignal): Promise<() => void> {
    if (signal?.aborted) {
      return Promise.reject(createImageValidationAbortError(signal));
    }
    if (this.active < this.maxConcurrent) {
      this.active++;
      return Promise.resolve(this.makeRelease());
    }
    return new Promise<() => void>((resolve, reject) => {
      const waiter: ImageValidationSemaphoreWaiter = {
        resolve: () => {
          if (waiter.settled) return;
          waiter.settled = true;
          if (waiter.signal && waiter.onAbort) {
            waiter.signal.removeEventListener('abort', waiter.onAbort);
          }
          resolve(this.makeRelease());
        },
        reject: (err: unknown) => {
          if (waiter.settled) return;
          waiter.settled = true;
          if (waiter.signal && waiter.onAbort) {
            waiter.signal.removeEventListener('abort', waiter.onAbort);
          }
          reject(err);
        },
        signal,
        settled: false,
      };
      if (signal) {
        const onAbort = (): void => {
          const idx = this.queue.indexOf(waiter);
          if (idx !== -1) {
            this.queue.splice(idx, 1);
          }
          waiter.reject(createImageValidationAbortError(signal));
        };
        waiter.onAbort = onAbort;
        signal.addEventListener('abort', onAbort, { once: true });
      }
      this.queue.push(waiter);
    });
  }

  private makeRelease(): () => void {
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.releaseOne();
    };
  }

  private releaseOne(): void {
    while (this.queue.length > 0) {
      const next = this.queue.shift()!;
      if (next.settled) continue;
      if (next.signal?.aborted) {
        next.reject(createImageValidationAbortError(next.signal));
        continue;
      }
      // Transfer the active slot directly so a newcomer cannot bypass FIFO order.
      next.resolve();
      return;
    }
    this.active--;
  }
}

const globalImageValidationSemaphore = new AsyncImageValidationSemaphore(GLOBAL_IMAGE_VALIDATION_CONCURRENCY);

/**
 * Per-validator bounded LRU of SHA-256 digests of already-validated images.
 * Keyed on the validator function reference via a `WeakMap` so swapping in a
 * test spy or upgrading from the pure-TS fallback to native full decode gets
 * an isolated cache without cross-test or cross-validator contamination.
 */
const validatedImageCaches = new WeakMap<object, Map<string, true>>();

let imageValidatorOverrideForTests: ((data: Uint8Array) => void | Promise<void>) | null = null;

/**
 * @internal Test-only hook to observe or simulate async image validation across
 * server endpoints without patching `@mlx-node/core` module bindings.
 */
export function __setImageValidatorForTests(fn: ((data: Uint8Array) => void | Promise<void>) | null): void {
  imageValidatorOverrideForTests = fn;
}

function getValidatedImageCache(validatorKey: object): Map<string, true> {
  let cache = validatedImageCaches.get(validatorKey);
  if (!cache) {
    cache = new Map();
    validatedImageCaches.set(validatorKey, cache);
  }
  return cache;
}

function hasValidatedImageDigest(cache: Map<string, true>, digest: string): boolean {
  if (!cache.has(digest)) return false;
  cache.delete(digest);
  cache.set(digest, true);
  return true;
}

function recordValidatedImageDigest(cache: Map<string, true>, digest: string): void {
  if (cache.has(digest)) {
    cache.delete(digest);
  } else if (cache.size >= VALIDATED_IMAGE_CACHE_MAX_ENTRIES) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
  cache.set(digest, true);
}

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    setImmediate(resolve);
  });
}

function hashImageBytes(data: Uint8Array): string {
  return createHash('sha256').update(data).digest('hex');
}

/**
 * Non-blocking preflight image validator for HTTP endpoints.
 *
 * Uses native libuv-backed `validateImageBytesAsync` when available, gated by a
 * process-wide shared concurrency semaphore (`GLOBAL_IMAGE_VALIDATION_CONCURRENCY`,
 * default 4) so concurrent HTTP requests cannot oversubscribe libuv's worker
 * pool or spike decoded-bitmap memory. Honors `signal` (`AbortSignal`) before
 * hashing, while queued in the shared semaphore, and between items so
 * disconnected clients stop scheduling native decode work immediately. Falls
 * back cleanly to sync `validateImageBytes` or pure-TS structural validation
 * (yielding between images) when running against an older native addon. Caches
 * validated image digests in a bounded per-validator LRU so unchanged
 * multi-turn images (e.g. stateless `/v1/messages` resends and
 * `/v1/messages/count_tokens`) are not decoded repeatedly.
 */
export async function validateRequestImagesAsync(
  messages: readonly ChatMessage[],
  options?: ValidateRequestImagesOptions | ((data: Uint8Array) => void | Promise<void>),
): Promise<void> {
  const opts: ValidateRequestImagesOptions = typeof options === 'function' ? { validator: options } : (options ?? {});
  const signal = opts.signal;
  if (signal?.aborted) {
    throw createImageValidationAbortError(signal);
  }

  const images: Uint8Array[] = [];
  for (const msg of messages) {
    if (!msg.images || msg.images.length === 0) continue;
    for (const img of msg.images) {
      images.push(img);
    }
  }
  if (images.length === 0) return;

  const customValidator = opts.validator;
  if (!customValidator) {
    // Fast-fail empty / non-Uint8Array / oversized payloads before hashing or
    // queuing libuv work.
    for (const img of images) {
      if (!(img instanceof Uint8Array) || img.byteLength === 0 || img.byteLength > MAX_IMAGE_BYTES) {
        throw new ImageProcessingError();
      }
    }
  }

  const coreBindings = core as unknown as {
    validateImageBytesAsync?: (data: Uint8Array) => Promise<void>;
    validateImageBytes?: (data: Uint8Array) => void;
  };
  const overrideValidator = customValidator ? undefined : (imageValidatorOverrideForTests ?? undefined);
  const nativeAsync =
    customValidator || overrideValidator
      ? undefined
      : typeof coreBindings.validateImageBytesAsync === 'function'
        ? coreBindings.validateImageBytesAsync
        : undefined;
  const syncValidator =
    customValidator || overrideValidator || nativeAsync
      ? undefined
      : typeof coreBindings.validateImageBytes === 'function'
        ? coreBindings.validateImageBytes
        : validateImageBytesFallback;

  const validatorKey: object | null = customValidator
    ? null
    : (overrideValidator ?? nativeAsync ?? syncValidator ?? null);
  const cache = validatorKey ? getValidatedImageCache(validatorKey) : null;

  let workItems: Array<{ img: Uint8Array; digest?: string }>;
  if (cache) {
    workItems = [];
    const seenInRequest = new Set<string>();
    let hashedSinceYield = 0;
    for (const img of images) {
      if (signal?.aborted) {
        throw createImageValidationAbortError(signal);
      }
      if (hashedSinceYield >= IMAGE_VALIDATION_DEFAULT_CONCURRENCY) {
        hashedSinceYield = 0;
        await yieldToEventLoop();
        if (signal?.aborted) {
          throw createImageValidationAbortError(signal);
        }
      }
      const digest = hashImageBytes(img);
      hashedSinceYield++;
      if (seenInRequest.has(digest) || hasValidatedImageDigest(cache, digest)) {
        continue;
      }
      seenInRequest.add(digest);
      workItems.push({ img, digest });
    }
  } else {
    workItems = images.map((img) => ({ img }));
  }

  if (workItems.length === 0) return;

  const rawConcurrency = opts.concurrency ?? IMAGE_VALIDATION_DEFAULT_CONCURRENCY;
  const requestedConcurrency = Math.max(
    1,
    Math.min(workItems.length, GLOBAL_IMAGE_VALIDATION_CONCURRENCY, Math.floor(rawConcurrency) || 1),
  );
  // On the synchronous fallback path, running >1 JS worker provides zero
  // parallelism and would execute multiple sync decodes back-to-back in one
  // turn. Serialize with an event-loop yield before each image instead.
  const workerCount = syncValidator ? 1 : requestedConcurrency;

  let nextIndex = 0;
  let firstError: ImageProcessingError | null = null;
  // Internal per-request abort controller: fires on either caller `signal`
  // abort OR the first validation failure so queued sibling workers leave the
  // shared semaphore immediately without waiting behind other requests.
  const requestAbort = new AbortController();
  let onExternalAbort: (() => void) | null = null;
  let externalAbortPromise: Promise<never> | null = null;
  if (signal) {
    externalAbortPromise = new Promise<never>((_resolve, reject) => {
      onExternalAbort = () => {
        const err = createImageValidationAbortError(signal);
        requestAbort.abort(err);
        reject(err);
      };
      if (signal.aborted) {
        onExternalAbort();
      } else {
        signal.addEventListener('abort', onExternalAbort, { once: true });
      }
    });
    // Avoid unhandled rejection if `workersPromise` settles first.
    externalAbortPromise.catch(() => {});
  }

  const runWorker = async (): Promise<void> => {
    while (firstError === null && !requestAbort.signal.aborted) {
      const idx = nextIndex++;
      if (idx >= workItems.length) return;
      const item = workItems[idx]!;
      let release: (() => void) | null = null;
      try {
        release = await globalImageValidationSemaphore.acquire(requestAbort.signal);
        if (firstError !== null || requestAbort.signal.aborted) return;

        if (customValidator) {
          const res = customValidator(item.img);
          if (res && typeof (res as Promise<void>).then === 'function') {
            await res;
          } else {
            await yieldToEventLoop();
          }
        } else if (overrideValidator) {
          const res = overrideValidator(item.img);
          if (res && typeof (res as Promise<void>).then === 'function') {
            await res;
          } else {
            await yieldToEventLoop();
          }
        } else if (nativeAsync) {
          await nativeAsync(item.img);
        } else if (syncValidator) {
          await yieldToEventLoop();
          if (firstError !== null || requestAbort.signal.aborted) return;
          syncValidator(item.img);
        }
        if (cache && item.digest !== undefined) {
          recordValidatedImageDigest(cache, item.digest);
        }
      } catch (err) {
        if (requestAbort.signal.aborted) {
          return;
        }
        if (firstError === null) {
          firstError =
            err instanceof ImageProcessingError
              ? err
              : new ImageProcessingError(err instanceof Error ? err.message : 'Could not process image');
          requestAbort.abort(firstError);
        }
        return;
      } finally {
        release?.();
      }
    }
  };

  const workersPromise = Promise.all(Array.from({ length: workerCount }, () => runWorker()));
  // Avoid unhandled rejection if `externalAbortPromise` wins the race while an
  // already-running worker finishes and releases its semaphore slot.
  workersPromise.catch(() => {});

  try {
    if (externalAbortPromise) {
      await Promise.race([workersPromise, externalAbortPromise]);
    } else {
      await workersPromise;
    }
  } finally {
    if (signal && onExternalAbort) {
      signal.removeEventListener('abort', onExternalAbort);
    }
  }

  if (signal?.aborted) {
    throw createImageValidationAbortError(signal);
  }
  if (firstError !== null) {
    throw firstError;
  }
}

/**
 * The native scheduler's verdict for a turn that cannot fit in memory even
 * alone. It is not a context overflow: compacting the prompt is not what
 * frees the memory, so agent overflow recovery does not key on it.
 */
export function isCapacityExhaustedError(error: unknown): boolean {
  return error instanceof Error && error.message.startsWith('capacity_exhausted:');
}

/**
 * The native scheduler gave up waiting for memory within its wait limit
 * (Splash `ResourceTimeout`): the server answers 503 and the client retries.
 * Takes an error or a streamed error's message.
 */
export function isResourceTimeoutError(error: unknown): boolean {
  return errorText(error).startsWith('resource_timeout:');
}

/**
 * A GPU command exhausted Metal memory; the native model failed its running
 * requests and reset its caches (Splash `metal_out_of_memory`): the server
 * answers 503 and the client retries. Takes an error or a streamed error's
 * message.
 */
export function isMetalOutOfMemoryError(error: unknown): boolean {
  return errorText(error).startsWith('metal_out_of_memory:');
}

/** The code of a native failure the client retries after a second (503), else null. */
export function retryableErrorCode(error: unknown): 'resource_timeout' | 'metal_out_of_memory' | null {
  if (isResourceTimeoutError(error)) {
    return 'resource_timeout';
  }
  if (isMetalOutOfMemoryError(error)) {
    return 'metal_out_of_memory';
  }
  return null;
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : typeof error === 'string' ? error : '';
}

/** Physical and trained context limits captured by a native model at load. */
export interface SessionContextLimits {
  trainedWindowTokens: number;
  effectiveWindowTokens: number;
  pagedBlockCapacity: number;
  pagedBlockSize: number;
  /**
   * The output budget fills the window: a prompt must leave room for one new
   * token and `maxNewTokens` is clamped to `window - prompt`. Otherwise
   * `maxNewTokens` is clamped to `window - prompt + 1`. An omitted budget
   * keeps the native default unless the flag below is set.
   */
  restOfWindowOutputBudget?: boolean;
  /** An omitted budget on `effectiveWindowTokens` is the rest of that window. */
  omittedBudgetIsRestOfWindow?: boolean;
  /** Format of the K/V a turn on `effectiveWindowTokens` writes. */
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  /** The model's `modelId` in `memoryGovernorStatus().scheduler`. */
  governorModelId?: number;
}

/** The window, K/V format and omitted-budget rule every turn takes. */
export interface ContextLane {
  windowTokens: number;
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  omittedBudgetIsRestOfWindow: boolean;
}

/**
 * The one window every turn takes, speculative or not (Splash
 * `EngineMemoryPlan` sizes one context).
 */
export function contextLane(limits: SessionContextLimits): ContextLane {
  return {
    windowTokens: limits.effectiveWindowTokens,
    ...(limits.kvFormat !== undefined ? { kvFormat: limits.kvFormat } : {}),
    omittedBudgetIsRestOfWindow: limits.omittedBudgetIsRestOfWindow === true,
  };
}

/** Whether a turn that leaves `enableMtp` unset runs with it on. */
export function mtpOnByDefault(model: SessionCapableModel): boolean {
  return typeof model.hasMtpWeights === 'function' && model.hasMtpWeights() && mtpAutoDefaultAllowed(model);
}

/**
 * Whether `err` is the native media-held delta rejection (see
 * {@link IMAGE_CHANGE_RESTART_PREFIX}). The native message begins with
 * the literal prefix and reaches both the sync and streaming bridges
 * unwrapped (NAPI surfaces `Error.from_reason` as `Error.message`
 * verbatim), so a `startsWith` match is exact.
 */
export function isMediaHeldRestartError(err: unknown): boolean {
  return err instanceof Error && err.message.startsWith(IMAGE_CHANGE_RESTART_PREFIX);
}

/**
 * Convert the parsed `ToolCallResult[]` emitted by the native chat
 * pipeline into the `ToolCall[]` shape expected by
 * `ChatMessage.toolCalls` (and, by extension, the jinja chat
 * templates on cold replay).
 *
 * Two shape differences to bridge:
 *
 *   1. `ToolCallResult.arguments` is `Record<string, unknown> | string`
 *      (already parsed by the native parser when status is "ok",
 *      preserved as the original string on parse failure). The
 *      `ChatMessage.toolCalls` contract is `arguments: string`, and
 *      the native tokenizer's `render_chat_template` pre-parses that
 *      string back into a `serde_json::Value` before handing it to
 *      jinja. We therefore `JSON.stringify` any non-string argument
 *      so the round-trip is lossless. Strings are passed through
 *      verbatim so a failed-to-parse payload retains its original
 *      bytes (the template then sees it as a quoted string, which is
 *      the safest available fallback).
 *   2. Only `status === "ok"` calls carry a well-formed
 *      `(name, arguments)` pair — the other statuses (`invalid_json`,
 *      `missing_name`, `parse_error`) are informational diagnostics
 *      that the native parser emits for observability and that the
 *      downstream chat template has no way to render. Preserving them
 *      on the replay path would inject garbage tool-call tags into
 *      the jinja output. We filter to `ok` entries only — matching the
 *      filter every other consumer (server response mapper, tool-use
 *      examples, README guidance) already applies.
 *
 * Returns `undefined` when the input is absent or yields no `ok`
 * entries so the assistant `ChatMessage` stays minimal (no empty
 * `toolCalls: []` field polluting the history).
 */
function toAssistantToolCalls(toolCalls: readonly ToolCallResult[] | undefined): ToolCall[] | undefined {
  if (!toolCalls || toolCalls.length === 0) return undefined;
  const out: ToolCall[] = [];
  for (const tc of toolCalls) {
    if (tc.status !== 'ok') continue;
    const argsStr = typeof tc.arguments === 'string' ? tc.arguments : JSON.stringify(tc.arguments);
    out.push({ id: tc.id, name: tc.name, arguments: argsStr });
  }
  return out.length > 0 ? out : undefined;
}

/**
 * Build an assistant `ChatMessage` from a just-completed turn's
 * decoded text, exact raw text, tool-call list, reasoning body, and resolved
 * thinking mode. LFM2 replays the exact raw content because its checkpoint
 * template does not consume structured reasoning; Qwen/Gemma retain their
 * structured fields. The assistant entry is appended to `this.history` after every
 * successful turn and is later read back by the native
 * `chatSessionStart` cold-replay path (image-change mid-session
 * restart, `startFromHistory*`, server-side `SessionRegistry`
 * cache-miss rebuild). Dropping `toolCalls`, `reasoningContent`, or
 * `thinkingEnabled` changes the rendered assistant bytes on replay:
 * tool responses lose their declaring call, reasoning disappears, or
 * an empty disabled-thinking channel is reinterpreted under the
 * current turn's mode.
 */
function buildAssistantMessage(
  text: string,
  toolCalls: readonly ToolCallResult[] | undefined,
  thinking: string | null | undefined,
  thinkingEnabled: boolean,
  rawText: string | null | undefined,
  replayRawText: boolean,
): ChatMessage {
  if (replayRawText) {
    return {
      role: 'assistant',
      content: rawText ?? text,
      thinkingEnabled,
    };
  }
  const calls = toAssistantToolCalls(toolCalls);
  const message: ChatMessage = {
    role: 'assistant',
    content: text,
    thinkingEnabled,
  };
  if (calls) {
    message.toolCalls = calls;
  }
  if (thinking != null) {
    message.reasoningContent = thinking;
  }
  return message;
}

/**
 * The raw assistant bytes of a reply cut at a stop match, for families whose
 * template replays raw content: the raw text before the visible stream (the
 * reasoning block) followed by the cut. `null` when the raw text does not end
 * with the visible stream, so the reasoning bytes cannot be told apart.
 */
function cutRawText(rawText: string | null, visibleStream: string, cut: string): string | null {
  if (rawText === null || !rawText.endsWith(visibleStream)) return null;
  return rawText.slice(0, rawText.length - visibleStream.length) + cut;
}

/**
 * Count the `ok`-status tool calls in a `ChatResult.toolCalls` /
 * terminal stream chunk. Used to detect the unsupported multi-call
 * fan-out pattern — the chat-session API only serves one tool call
 * per assistant turn because each `sendToolResult` dispatch
 * immediately re-opens the assistant turn, so a second result would
 * land after a new assistant reply and corrupt the conversation
 * structure. Non-`ok` entries (`parse_error`, `invalid_json`, etc.)
 * are ignored because the caller cannot respond to them anyway.
 */
function countOkToolCalls(toolCalls: readonly ToolCallResult[] | undefined): number {
  if (!toolCalls || toolCalls.length === 0) return 0;
  let n = 0;
  for (const c of toolCalls) {
    if (c.status === 'ok') n++;
  }
  return n;
}

/**
 * Select the assistant text committed after a successful stream.
 *
 * Default emitters expose parsed text on the terminal event, so an empty
 * value is authoritative for a tool-only turn and must not fall back to raw
 * streamed tool markup. Gemma's channel-aware emitter instead sends visible
 * text as deltas and an empty terminal value for ordinary no-tool replies, so
 * retain the accumulated visible text in that distinct shape.
 */
export function selectCommittedStreamText(
  finalText: string | null,
  accumulatedVisible: string,
  terminalTextAuthoritative: boolean | undefined,
): string {
  if (finalText == null) return accumulatedVisible;
  if (terminalTextAuthoritative === true) return finalText;
  if (terminalTextAuthoritative === false) return accumulatedVisible;
  if (finalText !== '') return finalText;
  return accumulatedVisible;
}

type ReplayCaptureResult = ChatResult & { publicRawText?: string };
type ReplayCaptureStreamEvent = ChatStreamEvent & {
  publicRawText?: string;
  textAuthoritative?: boolean;
};

function isThinkingOffEffort(effort: string | undefined): boolean {
  return effort === 'none' || effort === 'off';
}

/** Shallow-merge `over` onto `base`, skipping any `undefined` values in `over`. */
function mergeDefined(base: ChatConfig, over: ChatConfig): ChatConfig {
  const out: ChatConfig = { ...base };
  for (const [key, value] of Object.entries(over) as [string, unknown][]) {
    if (value !== undefined) {
      (out as Record<string, unknown>)[key] = value;
    }
  }
  return out;
}

function stripDefaultMaxNewTokensFlag(config: ChatConfig): ChatConfig {
  if (config.maxNewTokensIsDefault === undefined) {
    return config;
  }
  const copy: ChatConfig = { ...config };
  delete copy.maxNewTokensIsDefault;
  return copy;
}

function stripSynthesizedMaxNewTokens(config: ChatConfig): ChatConfig {
  if (config.maxNewTokens === undefined && config.maxNewTokensIsDefault === undefined) {
    return config;
  }
  const copy: ChatConfig = { ...config };
  delete copy.maxNewTokens;
  delete copy.maxNewTokensIsDefault;
  return copy;
}

/** Mirror the native default used by `resolve_include_reasoning`. */
function includesReasoning(config: ChatConfig): boolean {
  return config.includeReasoning ?? !isThinkingOffEffort(config.reasoningEffort);
}

/**
 * Session history must retain reasoning even when the caller hides it. Ask
 * native finalization for the full parsed turn without mutating the committed
 * request config; the public view is redacted again below.
 */
function withReplayReasoning(config: ChatConfig, model: SessionCapableModel): ChatConfig {
  if (includesReasoning(config)) return config;
  if (model.supportsReplayReasoningCapture?.() !== true) return config;
  // A zero-budget "none"/"off" turn cannot produce a reasoning body worth
  // replaying. Preserve the caller's native suppression flag for this common
  // short-generation path (for example title generation).
  if (isThinkingOffEffort(config.reasoningEffort) && (config.thinkingTokenBudget ?? 0) <= 0) {
    return config;
  }
  return { ...config, includeReasoning: true };
}

function publicChatResult(result: ChatResult, config: ChatConfig): ChatResult {
  if (includesReasoning(config)) return result;
  const safeRaw = (result as ReplayCaptureResult).publicRawText;
  return { ...result, thinking: undefined, rawText: safeRaw ?? result.text };
}

function publicStreamEvent(event: ChatStreamEvent, config: ChatConfig): ChatStreamEvent | null {
  if (includesReasoning(config)) return event;
  if (!event.done) {
    return event.isReasoning === true ? null : event;
  }
  const safeRaw = (event as ReplayCaptureStreamEvent).publicRawText;
  return { ...event, thinking: null, rawText: safeRaw ?? event.text };
}

/**
 * Structural interface matched by every generative model wrapper
 * (`Qwen35Model`, `Qwen35MoeModel`, `Lfm2Model`, `Gemma4Model`,
 * `MuseGlimmerModel`, `NemotronHModel`, `K2HorizonModel`, `Qwen3Model`,
 * and the Qianfan-OCR VLM wrapper). `ChatSession<M>` is
 * generic over `M extends SessionCapableModel` so each session
 * instance statically binds to a specific model's concrete type
 * (handy for IDE autocomplete) while the implementation remains
 * fully structural.
 */
export interface SessionCapableModel {
  /**
   * Optional lock-free model-thread health check (`false` after a caught panic
   * or unexpected worker thread exit). Never touches the MLX allocator.
   */
  isModelThreadHealthy?(): boolean;
  /** Optional diagnostic panic/exit reason from the model thread. */
  modelThreadPanicReason?(): string | null;
  /**
   * Optional non-generating chat-template tokenizer. Exposed by
   * wrappers that can count prompt tokens without running inference
   * (used by Anthropic `/v1/messages/count_tokens`).
   */
  applyChatTemplate?(
    messages: ChatMessage[],
    addGenerationPrompt?: boolean | null,
    tools?: ToolDefinition[] | null,
    enableThinking?: boolean | null,
    reasoningEffort?: string | null,
  ): Promise<Uint32Array> | Uint32Array;
  /**
   * Optional model-native planner for prompt formats whose media placeholders
   * expand after chat-template rendering. It returns the exact token length
   * that inference will prefill, without mutating model/session state.
   *
   * Qwen3.5 dense/MoE implement this with their loaded image processor. Models
   * without post-template expansion omit it and retain raw template counting.
   */
  expandedPromptTokenCount?(promptTokens: Uint32Array, messages: ChatMessage[]): Promise<number> | number;
  /**
   * Optional synchronous load-time snapshot of the model's usable context.
   * Qwen3.5 dense/MoE and Muse-Glimmer expose this when paged-cache sizing is
   * active.
   */
  contextLimits?(): SessionContextLimits;
  /**
   * Whether this loaded model instance has a complete image-input path.
   *
   * Optional so text-only and older wrappers continue to satisfy the
   * structural contract. Supporting native wrappers snapshot this value after
   * load, once the vision encoder/processor and any required cache backend are
   * known to be available.
   */
  supportsImages?(): boolean;
  /**
   * Whether this loaded model instance has a complete audio-input path.
   *
   * Optional so text-only and older wrappers continue to satisfy the
   * structural contract. Supporting native wrappers snapshot this value after
   * load, once the audio encoder/frontend is known to be available.
   */
  supportsAudio?(): boolean;
  /**
   * Whether this bundled wrapper can capture full reasoning internally while
   * returning a privacy-safe public result. Third-party implementations omit
   * this capability and keep their original `includeReasoning` config.
   */
  supportsReplayReasoningCapture?(): boolean;
  /**
   * Whether this model's checkpoint template expects historical reasoning
   * embedded in `message.content` instead of the structured
   * `reasoningContent` field.
   */
  replaysAssistantRawText?(): boolean;
  /**
   * Non-streaming entry points accept the platform-native AbortSignal.
   * The bundled wrappers translate it to the Rust atomic cancellation
   * flag without exposing the native two-phase handle API.
   */
  chatSessionStart(messages: ChatMessage[], config?: ChatConfig | null, signal?: AbortSignal): Promise<ChatResult>;
  chatSessionContinue(messages: ChatMessage[], config?: ChatConfig | null, signal?: AbortSignal): Promise<ChatResult>;
  chatSessionContinueTool(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
  ): Promise<ChatResult>;
  /**
   * The optional `signal` parameter on every streaming entry point is
   * plumbed into the `_runChatStream` fast-abort path in the wrapper
   * implementations. Callers that need client-disconnect-aware
   * cancellation (e.g. HTTP endpoints flipping an AbortController on
   * socket close) can attach one here and the native decode unwinds
   * at the next safepoint via `ChatStreamHandle.cancel()`. Non-signal
   * callers (the common direct-use path) just omit it. `control`
   * receives the native turn's progress reader and its `stop` while it
   * runs.
   */
  chatStreamSessionStart(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
    control?: ChatStreamControl,
  ): AsyncGenerator<ChatStreamEvent>;
  chatStreamSessionContinue(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
    control?: ChatStreamControl,
  ): AsyncGenerator<ChatStreamEvent>;
  chatStreamSessionContinueTool(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
    control?: ChatStreamControl,
  ): AsyncGenerator<ChatStreamEvent>;
  /**
   * Wipe the native KV caches and cached token history.
   *
   * Native models return a `Promise<void>` (the reset is dispatched
   * onto the model thread's command queue and resolves once
   * processed — H1a: a reset queued behind an in-flight turn must
   * park a promise, never the Node event loop). The union keeps
   * synchronous test doubles valid; every consumer in this file
   * `await`s the result so command-queue ordering is preserved
   * relative to subsequent session calls.
   */
  resetCaches(): void | Promise<void>;
  /**
   * Frees the weights, caches and state now; every later call fails. Qwen3.5
   * dense/MoE and Flash Next expose it; other wrappers free at GC.
   */
  dispose?(): Promise<unknown>;
  /** Release scheduler-owned state for one logical session owner. */
  releaseCacheOwner?(ownerId: string): void | Promise<void>;
  /**
   * Whether the underlying native model has the block-paged KV cache
   * adapter (`PagedKVCacheAdapter` + `BlockAllocator` + `LayerKVPool`)
   * active.
   *
   * `true` iff the adapter was successfully constructed at load time
   * (driven by the per-model `use_block_paged_cache` config flag, which
   * defaults to ON for Qwen3, LFM2 and Gemma4; Qwen3.5 dense/MoE ignore the
   * flag and have the adapter on every Metal load and never off Metal).
   *
   * When `true`, the native cache reuses SYS blocks across requests via
   * content-addressing in the `BlockAllocator`'s prefix-hash table —
   * the JS-side warm slot in
   * `SessionRegistry.getOrCreateWarmAny(requestedSystem, cacheSalt)` becomes
   * redundant for stateless `/v1/messages` traffic. The server
   * endpoint reads this getter to decide whether to allocate a fresh
   * `ChatSession` per request (paged-active) or to lease the warm slot
   * (non-paged); see `packages/server/src/endpoints/messages.ts`.
   *
   * Optional on the structural interface so models that pre-date the
   * NAPI getter (notably `QianfanOCRModel` from `@mlx-node/vlm`, which
   * has no paged-adapter wiring) still satisfy the type contract — a
   * missing getter is treated as `false` (not paged) by callers.
   * Surfaced as a synchronous method on every native wrapper that DOES
   * support paged so the routing decision in the server doesn't need a
   * model-thread roundtrip per request — the value is captured at load
   * time and never changes for a given model instance.
   */
  hasBlockPagedCache?(): boolean;
  normalizeReasoningEffort?(effort: string | undefined): string | undefined;
  /**
   * Maximum number of independent chat sequences this model can advance in
   * one scheduler lane. Models without a continuous-batching scheduler omit
   * the method and remain on the server's single-dispatch lane.
   *
   * The value is synchronous and fixed for normal server operation so the
   * per-model admission semaphore can be constructed without a model-thread
   * round trip. A value below two is treated as exclusive execution.
   */
  maxConcurrentSequences?(): number;
  /**
   * MTP: whether the underlying native model can run speculative
   * decoding. Surfaced by `Qwen3_5Model` / `Qwen3_5MoeModel` (an MTP
   * head shipped in the checkpoint, or an external DFlash2 companion on
   * dense or MoE Qwen3.5) and by
   * `Gemma4Model` (an external draft model — DSpark or Google gemma-4
   * assistant, auto-detected from the draft's config.json — attached
   * via `loadModel` / `loadSession` `draftModelPath`; NOT in-checkpoint
   * MTP heads); all other native wrappers omit the method, in
   * which case callers treat a missing getter as `false` (no MTP).
   *
   * When `true`, {@link ChatSession#mergeConfig} auto-defaults the
   * per-request `enableMtp` flag to `true` — the speculative-decode
   * path takes over unless the caller explicitly opts out by passing
   * `enableMtp: false` in their `ChatConfig` overlay. When `false`
   * (or the method is missing), `enableMtp` is left untouched.
   *
   * A pure CAPABILITY query: `true` means speculative decoding is available,
   * not that it is a win. A family with a complete but unprofitable head
   * suppresses the auto-default via {@link SessionCapableModel.mtpAutoEnabled}
   * while still reporting `true` here.
   *
   * Synchronous on every supporting wrapper so the auto-default check
   * doesn't need a model-thread roundtrip per call — the value is
   * captured at load time and never changes for a given model
   * instance.
   *
   * ## Companion `ChatConfig` knobs (only meaningful when `enableMtp` is on)
   *
   * Two related `ChatConfig` fields tune the speculative-decode loop.
   * They are forwarded verbatim to the native side via
   * {@link SendOptions.config} (per-call overlay) or
   * {@link ChatSessionOptions.defaultConfig} (session default), and
   * `mergeConfig` shallow-merges per-call over per-session so an
   * explicit per-send value always wins over the session default for
   * the same field.
   *
   * - **`mtpDepth`** — pins the MTP draft depth per speculative cycle.
   *   On Qwen3.5 native MTP heads it is clamped to `[1, 5]` by the
   *   verify FFI contract, and when unset native code currently pins
   *   depth 1. Setting `mtpDepth` explicitly pins that value unless
   *   the caller also passes `mtpAdaptiveDepth: true` to opt into
   *   adaptive depth with the supplied maximum/seed. External draft models
   *   resolve the field against their checkpoint width instead — see below.
   * - **`mtpAdaptiveDepth`** — toggles the adaptive depth policy.
   *   Defaults to OFF for native MTP and assistants (Gemma4 DSpark has the
   *   family override documented below). When ON, the native-MTP default
   *   mode runs a 5-state machine
   *   (`Explore` → `Full` → {`NeighborProbe` | `Reduced` → `Probe`})
   *   with per-depth EMA tracking of
   *   `accepted_tokens / cycle_wall_ns` and picks the depth that
   *   maximizes that rate (DFlash-style, EMA decay α=0.3, drop-back
   *   threshold 0.75). `MLX_MTP_ADAPTIVE_DEPTH_MODE=expected-value`
   *   instead uses the MTPLX-style intra-cycle expected-value gate; by
   *   default it stops at its base depth, with deeper expansion kept
   *   research-only behind `MLX_MTP_EV_ALLOW_DEEPEN=1`.
   *   An explicit `false` always wins, pinning the chosen `mtpDepth` for
   *   every cycle. When `enableMtp` is false (or the model has no MTP
   *   head) the field is ignored.
   *
   * The defaults for both `mtpDepth` and `mtpAdaptiveDepth` are
   * applied on the native side (see
   * `crates/mlx-core/src/models/qwen3_5/chat_common.rs` MTP runtime
   * flag inventory), so omitting them from `defaultConfig` /
   * `SendOptions.config` is the recommended path for callers that
   * just want speculative decoding "on with sensible defaults".
   *
   * ## Qwen DFlash2 (`draftModelPath`)
   *
   * A dense Qwen3.8 target can attach `z-lab/Qwen3.8-27B-DFlash2`; a
   * 35B-A3B MoE target can attach `incoai/Qwen3.6-35B-A3B-DFlash2`. The
   * checkpoint block size is 8 total target rows: one anchor plus seven
   * proposals. The full checkpoint width is used; `mtpDepth` is ignored.
   * For MoE targets, `mtpAdaptiveDepth: true` selects how many of those
   * rows to verify using draft confidence and measured cycle cost. It skips
   * routed expert work beyond that prefix and caps acceptance accordingly;
   * physical cache shapes stay at eight rows. The default verifies all rows.
   * Dense DFlash2 targets ignore `mtpAdaptiveDepth`.
   * Native MTP and other draft families retain their own adaptive policies.
   * DFlash2 uses flat target caches so hybrid GDN state can be rewound by
   * snapshot plus tape replay after verification.
   *
   * ## Qwen3.8-Flash-Next DFlash2 (`draftModelPath`)
   *
   * A `qwen4_exp` target attaches `incoai/Qwen3.8-Flash-Next-DFlash2` only
   * from `draftModelPath`; the loader and the host never find it on disk.
   * A verify takes the anchor and up to three proposals (4 rows). The knobs
   * pick its rows (resolved in `qwen4_exp/mod.rs` `resolve_params`):
   *
   * - both unset (the server's `generation_mode: "mtp"`): the draft's rule
   *   picks 1-4 rows per cycle from its confidence and the turn's record;
   * - `mtpAdaptiveDepth: true`: the rule, at most `mtpDepth` + 1 rows;
   * - `mtpDepth` set and `mtpAdaptiveDepth` unset or `false`: a fixed
   *   `mtpDepth` + 1 rows (`mtpDepth` capped at 3); `mtpAdaptiveDepth:
   *   false` alone: a fixed 4 rows;
   * - sampled (temperature > 0): fixed rows, as the line before.
   *
   * A turn drafts only when it starts alone on a whole store (`direct`, every
   * expert slot) whose banks are filled; any other turn decodes plain.
   *
   * ## Gemma4 external drafts (`draftModelPath`)
   *
   * Gemma4 reinterprets the knobs per draft variant (resolved in
   * `gemma4/model.rs` `resolve_params`, always from the RAW config
   * value — the engine's central `[1, 5]` clamp is an MTP-head
   * contract that does not apply to external drafts):
   *
   * - **DSpark**: with both knobs unset, full draft blocks (the
   *   checkpoint's block size — 7 tokens on
   *   `dspark_gemma4_12b_block7`) run behind a short per-turn measurement
   *   against target-only AR. If DSpark loses on the current host/context,
   *   that turn permanently falls back to exact target-only decoding. An
   *   insufficiently long generation budget preserves the fixed-block path.
   *   An explicit `mtpDepth` acts as a CAP on the block (clamped to
   *   `[1, blockSize]`) and pins it unless `mtpAdaptiveDepth: true` opts the
   *   guard back in. Explicit `mtpAdaptiveDepth: false` disables the guard.
   * - **Assistant** (Google `gemma-4-*-it-assistant`): chained AR
   *   drafting has no checkpoint-pinned block size — an unset
   *   `mtpDepth` drafts 3 tokens per cycle (`ASSISTANT_DEFAULT_DEPTH`,
   *   a quality/latency tradeoff, not a checkpoint contract), and an
   *   explicit `mtpDepth` clamps to `[1, 8]` (`ASSISTANT_MAX_DEPTH`).
   *
   * `mtpAdaptiveDepth` remains ignored for the assistant variant. Qwen3.5
   * native-MTP semantics above are unchanged.
   */
  hasMtpWeights?(): boolean;
  /**
   * Whether {@link ChatSession#mergeConfig} should turn `enableMtp` ON for this
   * model when the caller sets nothing. Separate from
   * {@link SessionCapableModel.hasMtpWeights}, which stays a pure capability
   * query — a family that routes `enableMtp` turns into an exclusive scheduler
   * lane and out of continuous batching can be a net loss at default settings.
   *
   * Absent or `true` → auto-default whenever `hasMtpWeights()` is `true`, so
   * every family predating this method behaves identically. `false` → leave
   * `enableMtp` undefined. A DEFAULT, not a ban: an explicit `enableMtp: true`
   * still enables speculation.
   */
  mtpAutoEnabled?(): boolean;
}

/** Per-call options for {@link ChatSession#send} / `sendStream`. */
export interface SendOptions {
  /**
   * Optional image bytes attached to this user turn. When the image
   * set differs from the session's current `lastImagesKey`, the
   * session forcibly restarts via `chatSessionStart`.
   */
  images?: Uint8Array[];
  /**
   * Optional audio bytes (encoded WAV) attached to this user turn. Whenever
   * non-empty `audio` is explicitly attached to a turn (even if its bytes
   * match a prior turn's clip), the session routes through `chatSessionStart`
   * so the new user message keeps its audio attachment. Omitting `audio`
   * after an audio turn still takes the continuation path.
   */
  audio?: Uint8Array[];
  /**
   * Per-call `ChatConfig` overlay applied on top of the session's
   * `defaultConfig`. `reuseCache` is always forced on regardless of
   * what the caller passes. The overlay is shallow-merged on top of
   * the session default, so per-call values always win over per-session
   * values for the same field — including the speculative-decode
   * knobs `enableMtp`, `mtpDepth`, and `mtpAdaptiveDepth`. See
   * {@link SessionCapableModel.hasMtpWeights} for the full MTP knob
   * surface and default-resolution rules.
   */
  config?: ChatConfig;
  /**
   * Optional AbortSignal for client-disconnect-aware cancellation.
   *
   * Streaming entry points (`sendStream`, `sendToolResultStream`,
   * `startFromHistoryStream`): the inner `_runChatStream` adapter wakes
   * from `waitForItem()` on abort, calls `handle.cancel()` on the
   * native handle, and unwinds the stream without throwing an
   * AbortError — the outer consumer's `for await` just ends early.
   *
   * Non-streaming entry points (`send` / `sendToolResult` /
   * `startFromHistory`) honor it too (H2): an already-aborted signal
   * rejects before dispatch, and the bundled model wrappers translate a
   * mid-turn abort to the native turn flag. The public method remains one
   * ordinary Promise and rejects with `"chat session cancelled"`.
   *
   * Intended for HTTP endpoints that flip a controller on
   * `res.once('close', …)` so client disconnect stops the native
   * decode at the next safepoint rather than running it to completion
   * under the per-model mutex.
   */
  signal?: AbortSignal;
}

/** Constructor options for {@link ChatSession}. */
export interface ChatSessionOptions {
  /**
   * Optional system prompt prepended as the first message on turn 1.
   * Subsequent turns don't re-inject the system prompt — the cache
   * already holds it.
   */
  system?: string;
  /**
   * Default `ChatConfig` applied to every `send()` / `sendStream()`
   * / `sendToolResult()` call. Per-call config is shallow-merged on
   * top of this, and `reuseCache` is forced on. Speculative-decode
   * knobs (`enableMtp`, `mtpDepth`, `mtpAdaptiveDepth`) can be parked
   * here as session-wide defaults and overridden per call via
   * {@link SendOptions.config}; see
   * {@link SessionCapableModel.hasMtpWeights} for the MTP knob surface
   * and default-resolution rules.
   */
  defaultConfig?: ChatConfig;
  /**
   * Optional sampling defaults applied on top of `defaultConfig` when a turn
   * runs in non-thinking mode (`reasoningEffort` is `'none'` or `'off'`).
   * Per-call overlay fields still take precedence so explicit caller values
   * (`temperature`, `topP`, `topK`, `presencePenalty`, etc.) always win.
   */
  nonThinkingSamplingDefaults?: ChatConfig;
}

/**
 * SHA-256 byte-identity key for a length-framed list of byte buffers.
 * Returns `null` for an empty/absent list so callers can distinguish
 * "no media" from "media changed". Shared by the image and audio keys.
 *
 * Uses `node:crypto`'s native SHA-256 rather than a hand-rolled JS hash
 * loop: hashing large image/audio buffers byte-at-a-time in JS is
 * 25-60x slower than the native digest (measured: 5MB ~105ms JS loop
 * vs ~1.8ms native) and this runs synchronously on the event loop
 * before any `await` in `send()`/`sendStream()`, so the JS loop's cost
 * was a real head-of-line-blocking stall for every other request
 * handled by the same process.
 *
 * The key is order-sensitive: `[A, B]` and `[B, A]` produce different keys,
 * matching the positional semantics of the underlying VLM chat template.
 * Kept fully sync so `send()` can stay synchronous in its routing decision.
 */
function computeByteListKey(buffers: Uint8Array[] | undefined): string | null {
  if (!buffers || buffers.length === 0) return null;
  const hash = createHash('sha256');
  // Frame each buffer with a 4-byte little-endian length prefix (and a
  // leading count prefix) so `[ab, c]` and `[a, bc]` — and different
  // buffer counts — hash to distinct values.
  const prefix = new Uint8Array(4);
  const prefixView = new DataView(prefix.buffer);
  prefixView.setUint32(0, buffers.length, true);
  hash.update(prefix);
  for (const buf of buffers) {
    prefixView.setUint32(0, buf.byteLength, true);
    hash.update(prefix);
    hash.update(buf);
  }
  return hash.digest('hex');
}

/**
 * The prompt tokens a turn prefills: the chat template rendered with the
 * turn's tools and reasoning effort, widened for images/audio where the model
 * expands them. Context clamping and Messages `count_tokens` share it.
 */
export async function countPromptTokens(
  model: Pick<SessionCapableModel, 'applyChatTemplate' | 'expandedPromptTokenCount'>,
  messages: ChatMessage[],
  config: Pick<ChatConfig, 'tools' | 'reasoningEffort'>,
): Promise<number> {
  if (typeof model.applyChatTemplate !== 'function') {
    throw new Error('countPromptTokens: the model has no applyChatTemplate()');
  }
  const effort = config.reasoningEffort;
  const enableThinking = effort === undefined ? null : !isThinkingOffEffort(effort);
  const tokens = await model.applyChatTemplate(messages, true, config.tools ?? null, enableThinking, effort ?? null);
  const hasMedia = messages.some((message) => (message.images?.length ?? 0) > 0 || (message.audio?.length ?? 0) > 0);
  if (!hasMedia || typeof model.expandedPromptTokenCount !== 'function') {
    return tokens.length;
  }
  const promptTokens = await model.expandedPromptTokenCount(tokens, messages);
  if (!Number.isSafeInteger(promptTokens) || promptTokens < tokens.length) {
    throw new Error(
      `ChatSession: expandedPromptTokenCount returned invalid length ${promptTokens} ` +
        `(rendered template length is ${tokens.length})`,
    );
  }
  return promptTokens;
}

/**
 * Cross-model chat session. See module docstring for design notes.
 *
 * The generic parameter `M` statically captures the concrete model
 * type so the structural interface stays as expressive as the
 * concrete one. Internally the class only uses the
 * `SessionCapableModel` surface.
 */
export class ChatSession<M extends SessionCapableModel = SessionCapableModel> {
  private readonly model: M;
  private readonly system: string | undefined;
  private readonly defaultConfig: ChatConfig;
  private readonly nonThinkingSamplingDefaults: ChatConfig | undefined;
  /**
   * Stable native cache/scheduler identity for this JS session.
   *
   * Direct HTTP callers do not carry the agent provider's cacheOwnerId. If
   * they reach a paged model without an owner, native must conservatively use
   * the legacy exclusive lane because sequence zero cannot represent two live
   * requests. Give every ChatSession its own identity while still allowing an
   * explicit provider identity to override it.
   */
  private cacheOwnerId: string | null = null;
  /** The native owner used by this session, retained as a set for retryable release. */
  private readonly nativeCacheOwnerIds = new Set<string>();
  private disposed = false;
  /** Tool definitions are conversation state for deterministic template replay. */
  private activeTools: ToolDefinition[] | undefined;

  /**
   * Full conversation history tracked on the TS side. Appended to on
   * every successful turn and sent on every role-aware native turn so
   * the model-provided template remains the sole prompt authority.
   */
  private history: ChatMessage[] = [];

  /**
   * Hex-encoded byte-identity key of the image set currently bound
   * to the server's KV cache (SHA-256; see `computeByteListKey`).
   * `null` when no images are cached. A `send()` whose new key
   * differs triggers a full `chatSessionStart` restart.
   */
  private lastImagesKey: string | null = null;

  /**
   * Hex-encoded byte-identity key of the trailing audio set in `history`
   * (see {@link computeByteListKey}), or `null` when no audio is cached.
   */
  private lastAudioKey: string | null = null;

  private turnCount = 0;
  private inFlight = false;
  /** A failed/abandoned native turn must be followed by a full replay. */
  private needsFullReplay = false;
  /** The in-flight `startFromHistoryStream` turn's stop, and its cut once stopped. */
  private activeStop: { control: ChatStreamControl; cut: string | null } | null = null;

  /**
   * Count of `ok` tool calls emitted by the prior assistant turn, or
   * `null` when the prior turn produced none. Gates every continuation
   * entry point on the tool-call resolution invariant because each
   * native `chat_session_continue*` dispatch re-opens the assistant
   * turn:
   *
   *   - A plain text `send` / `sendStream` after ANY outstanding tool
   *     call would orphan the call(s) by weaving a fresh user turn
   *     between the assistant's `tool_call` and any response.
   *   - A `sendToolResult` / `sendToolResultStream` is only servable
   *     when exactly one tool call is outstanding. A multi-call
   *     fan-out (`> 1`) cannot be resolved one result at a time — the
   *     siblings would be separated by fresh assistant replies — so
   *     those entry points also reject.
   *
   * Cleared on every successful commit whose new turn emits zero `ok`
   * tool calls, and on `reset()`. See `assertCanSendPlain` /
   * `assertCanSendToolResult` for the per-entry-point gate logic.
   */
  private unresolvedOkToolCallCount: number | null = null;

  constructor(model: M, options: ChatSessionOptions = {}) {
    this.model = model;
    this.system = options.system;
    this.defaultConfig = options.defaultConfig ?? {};
    this.nonThinkingSamplingDefaults = options.nonThinkingSamplingDefaults;
    this.activeTools = this.defaultConfig.tools;
  }

  /**
   * Number of completed turns. Increments only after a successful
   * round-trip — in-flight or failed calls leave this untouched.
   */
  get turns(): number {
    return this.turnCount;
  }

  /**
   * Ends the in-flight {@link startFromHistoryStream} turn at the native
   * step it is running, as a completion (Splash `RuntimeCall.stop`, sent on
   * a stop-sequence match). The turn commits `committedText` as the
   * assistant reply with no tool calls, its done event carries that text
   * with `finishReason: 'stop'`, and the next `send` replays the full
   * history (native history holds the tokens decoded past the cut).
   * Returns whether the native stop was sent: `false` when no stoppable
   * turn is in flight, its native stream has not started yet, it was already
   * stopped, or a cancel ended it first. A `false` changes nothing (Splash
   * `RuntimeCall._request_end`), so the caller may retry.
   */
  stop(committedText: string): boolean {
    const active = this.activeStop;
    if (active === null || active.cut !== null) return false;
    if (active.control.stop?.() !== true) return false;
    active.cut = committedText;
    return true;
  }

  /** Whether the session currently has images bound to its cache. */
  get hasImages(): boolean {
    return this.lastImagesKey !== null;
  }

  /** Load-time physical context snapshot, when exposed by the model. */
  contextLimits(): SessionContextLimits | undefined {
    return this.model.contextLimits?.();
  }

  /** Authoritative image-input capability of the loaded native model. */
  supportsImages(): boolean {
    return this.model.supportsImages?.() === true;
  }

  /**
   * Render and validate a complete message list against the model's physical
   * context window without starting inference or mutating session/native cache
   * state.
   *
   * HTTP streaming callers use this before committing SSE headers so an
   * oversized prompt can still receive a protocol-shaped 400 response without
   * delaying those headers until image processing, prefill, or the first
   * generated token. The returned config carries the same output-budget clamp
   * applied by the send entry points; those entry points intentionally repeat
   * the check against their own authoritative history before native dispatch.
   */
  async preflightContextCapacity(messages: readonly ChatMessage[], config?: ChatConfig): Promise<ChatConfig> {
    if (this.inFlight) {
      throw new Error('ChatSession: cannot preflight context capacity while a send() is in flight');
    }
    return await this.constrainToContextCapacity(messages.slice(), this.mergeConfig(config, false));
  }

  /**
   * Capacity-preflight one pending user/tool message against this session's
   * preserved history without starting inference or mutating cache state.
   *
   * This is the exact counterpart of the delta `send*` paths. It matters for
   * server-side prompt-cache hits where the HTTP request contains only the new
   * message while the leased ChatSession owns the earlier conversation.
   */
  async preflightPendingContextCapacity(pending: ChatMessage, config?: ChatConfig): Promise<ChatConfig> {
    if (this.inFlight) {
      throw new Error('ChatSession: cannot preflight pending context capacity while a send() is in flight');
    }
    if (pending.role === 'user') {
      this.assertCanSendPlain('sendStream');
    } else if (pending.role === 'tool') {
      this.assertCanSendToolResult('sendToolResultStream');
    } else {
      throw new Error('ChatSession: pending context capacity preflight requires a user or tool message');
    }
    return await this.constrainToContextCapacity(this.historyWithPending(pending), this.mergeConfig(config, false));
  }

  /**
   * Count of `ok` tool calls from the most recent assistant turn, or
   * `null` when the trailing turn produced none. Non-null means the
   * session is parked on an unresolved tool-call turn and the only
   * forward-progress move is `sendToolResult*()` against one of the
   * outstanding ids — and only when the count is exactly 1. A
   * multi-call fan-out (`> 1`) cannot be served by the chat-session
   * API at all; server endpoints should pre-check this getter and
   * route around a fan-out via `reset()` + `primeHistory()` +
   * `startFromHistory()` cold replay that resolves every sibling in
   * one atomic jinja render.
   *
   * The flag updates after every successful `send` / `sendStream` /
   * `sendToolResult` / `sendToolResultStream` / `startFromHistory*`
   * commit, and after `primeHistory()` (from the trailing assistant
   * message's `toolCalls.length`). `reset()` clears it.
   */
  get pendingUnresolvedToolCallCount(): number | null {
    return this.unresolvedOkToolCallCount;
  }

  /**
   * Send a user message and resolve with the assistant reply.
   *
   * Turn 0 and any turn whose image set changed dispatch through
   * `chatSessionStart`. Later turns pass the same complete structured
   * history through `chatSessionContinue`; native code renders the
   * model template and reuses KV on an exact token-prefix match.
   */
  async send(userMessage: string, opts: SendOptions = {}): Promise<ChatResult> {
    if (this.inFlight) {
      throw new Error('ChatSession: concurrent send() not allowed; await the previous call first');
    }
    this.assertCanSendPlain('send');
    this.inFlight = true;
    try {
      const mergedConfig = this.mergeConfig(opts.config);
      const newImagesKey = computeByteListKey(opts.images);
      const newAudioKey = computeByteListKey(opts.audio);
      // Only an explicit NEW image set can trigger a forced restart. Omitting
      // `images` (key === null) is interpreted as "keep the current image cache
      // state" — the server-side cache already holds any prior media context,
      // so a text-only follow-up like "what about the top-right?" can ask
      // native code to verify/reuse the templated history.
      //
      // For audio, whenever the caller explicitly attaches `opts.audio` to THIS
      // turn (`newAudioKey !== null`) — even if its bytes match a prior turn's
      // clip — we MUST route through the start path so the new user message
      // carries its attached audio instead of being dropped by the text-only
      // continuation shortcut. Omitting `audio` still takes the cheap delta path.
      const imageChanged = newImagesKey !== null && newImagesKey !== this.lastImagesKey;
      const hasExplicitAudio = newAudioKey !== null;
      const isFirstTurn = this.turnCount === 0;
      const replayRequired = this.needsFullReplay;

      if (isFirstTurn || imageChanged || hasExplicitAudio || replayRequired) {
        return await this.runStartPath(
          userMessage,
          opts.images,
          opts.audio,
          imageChanged || hasExplicitAudio || replayRequired,
          isFirstTurn,
          mergedConfig,
          opts.signal,
        );
      }

      // Role-aware continuation: pass the complete structured transcript.
      // Native code renders it with the checkpoint template and only reuses
      // the live cache when the resulting tokens exactly extend that cache.
      const pendingUser: ChatMessage = { role: 'user', content: userMessage };
      const pendingHistory = this.historyWithPending(pendingUser);
      const constrainedConfig = await this.constrainToContextCapacity(pendingHistory, mergedConfig);
      let result: ChatResult;
      try {
        result = await this.runNonStreamingNative(
          'continue',
          pendingHistory,
          withReplayReasoning(constrainedConfig, this.model),
          opts.signal,
        );
      } catch (err) {
        if (!isMediaHeldRestartError(err)) {
          this.needsFullReplay = true;
          throw err;
        }
        // The native session holds media KV (gemma4 after an image/audio
        // turn) and refused the continuation. Transparently replay the full
        // conversation through the cold start path. The earlier media turn
        // already lives in `this.history`, so the start path re-renders it;
        // the trailing-media keys keep `lastImagesKey`/`lastAudioKey`
        // consistent across the replay. The continuation path has NOT pushed
        // `userMessage` yet, so `runStartPath` pushing it adds no duplicate.
        return await this.runStartPath(userMessage, undefined, undefined, true, false, constrainedConfig, opts.signal);
      }
      this.history.push(pendingUser);
      this.history.push(
        buildAssistantMessage(
          result.text,
          result.toolCalls,
          result.thinking,
          result.thinkingEnabled,
          result.rawText,
          this.model.replaysAssistantRawText?.() === true,
        ),
      );
      this.turnCount++;
      this.commitActiveTools(constrainedConfig);
      this.recordToolCallFanout(result.toolCalls);
      return publicChatResult(result, constrainedConfig);
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Streaming variant of {@link ChatSession#send}.
   *
   * Routing matches `send()`. The assistant reply is accumulated
   * from stream deltas and pushed to `history` only after a
   * successful terminal chunk (`done: true` with non-error
   * `finishReason`). Caller break, mid-stream exceptions, and error
   * finishes all leave `turnCount` untouched and the history
   * un-appended for the turn so the next call re-routes through the
   * start path.
   */
  async *sendStream(userMessage: string, opts: SendOptions = {}): AsyncGenerator<ChatStreamEvent> {
    if (this.inFlight) {
      throw new Error('ChatSession: concurrent send() not allowed; await the previous call first');
    }
    this.assertCanSendPlain('sendStream');
    this.inFlight = true;
    try {
      const mergedConfig = this.mergeConfig(opts.config);
      const newImagesKey = computeByteListKey(opts.images);
      const newAudioKey = computeByteListKey(opts.audio);
      // Only an explicit NEW image set can trigger a restart. Omitting
      // `images` (key === null) is interpreted as "keep the current image cache
      // state" — the server-side cache already holds any prior media context,
      // so a text-only follow-up like "what about the top-right?" can stay on
      // the cheap delta path even after a media turn.
      //
      // Explicit `opts.audio` (`newAudioKey !== null`) always routes through
      // the start stream path so attached audio clips — including repeated
      // identical clips — are preserved on the new user message rather than
      // dropped by the text-only continuation shortcut.
      const imageChanged = newImagesKey !== null && newImagesKey !== this.lastImagesKey;
      const hasExplicitAudio = newAudioKey !== null;
      const isFirstTurn = this.turnCount === 0;
      const replayRequired = this.needsFullReplay;

      if (isFirstTurn || imageChanged || hasExplicitAudio || replayRequired) {
        yield* this.runStartStreamPath(
          userMessage,
          opts.images,
          opts.audio,
          imageChanged || hasExplicitAudio || replayRequired,
          isFirstTurn,
          mergedConfig,
          opts.signal,
        );
        return;
      }

      // Delta continue stream: text-only.
      const pendingUser: ChatMessage = { role: 'user', content: userMessage };
      const pendingHistory = this.historyWithPending(pendingUser);
      const constrainedConfig = await this.constrainToContextCapacity(pendingHistory, mergedConfig);
      let sawFinal = false;
      let accumulated = '';
      let accumulatedVisible = '';
      let finalRaw: string | null = null;
      let finalReplayRaw: string | null = null;
      let finalTextAuthoritative: boolean | undefined;
      let finalToolCalls: readonly ToolCallResult[] | undefined;
      let finalThinking: string | null = null;
      let finalThinkingEnabled = false;
      // Set when the media-held rejection re-routes this turn through the
      // cold start stream. The replay path owns the history push, turnCount
      // increment, and media-key rehydration, so the commit `finally` below
      // must NOT also fire.
      let delegated = false;
      try {
        try {
          for await (const event of this.model.chatStreamSessionContinue(
            pendingHistory,
            withReplayReasoning(constrainedConfig, this.model),
            opts.signal,
          )) {
            if (event.done) {
              if (event.finishReason !== 'error') {
                sawFinal = true;
                finalRaw = event.text;
                finalReplayRaw = event.rawText;
                finalTextAuthoritative = (event as ReplayCaptureStreamEvent).textAuthoritative;
                finalToolCalls = event.toolCalls;
                finalThinking = event.thinking;
                finalThinkingEnabled = event.thinkingEnabled;
              }
            } else {
              accumulated += event.text;
              if (event.isReasoning !== true) {
                accumulatedVisible += event.text;
              }
            }
            const publicEvent = publicStreamEvent(event, constrainedConfig);
            if (publicEvent !== null) yield publicEvent;
          }
        } catch (err) {
          // The native session holds media KV (gemma4 after an image/audio
          // turn) and refused the text delta. The streaming bridge re-throws
          // that rejection on the first iteration, BEFORE any chunk is
          // emitted — the native guard fires ahead of any prefill, so
          // `!sawFinal && accumulated === ''` is guaranteed here. Replay the
          // full conversation through the cold start stream. Any non-prefix
          // error, or any error after tokens were already emitted, must
          // propagate unchanged.
          if (!isMediaHeldRestartError(err) || sawFinal || accumulated !== '') {
            throw err;
          }
          delegated = true;
          yield* this.runStartStreamPath(
            userMessage,
            undefined,
            undefined,
            true,
            false,
            constrainedConfig,
            opts.signal,
          );
          return;
        }
      } finally {
        // finally runs for normal completion, mid-stream throw,
        // caller `break` (which calls `iterator.return()` and
        // short-circuits the suspended yield), and error-finish
        // chunks alike. The delta path doesn't push to history until
        // commit, so the rollback branch is a no-op: nothing to
        // undo, and the native cache state is managed by the Rust
        // save_cache_state path on its own. When the media-held
        // rejection delegated to the replay stream, that path already
        // committed (or rolled back) — so this commit must stay off.
        if (sawFinal && !delegated) {
          this.history.push(pendingUser);
          this.history.push(
            buildAssistantMessage(
              selectCommittedStreamText(finalRaw, accumulatedVisible, finalTextAuthoritative),
              finalToolCalls,
              finalThinking,
              finalThinkingEnabled,
              finalReplayRaw,
              this.model.replaysAssistantRawText?.() === true,
            ),
          );
          this.turnCount++;
          this.commitActiveTools(constrainedConfig);
          this.recordToolCallFanout(finalToolCalls);
        } else if (!delegated) {
          // Qwen commits cancelled/failed delta tokens to its native cached
          // history even though this JS turn is intentionally uncommitted.
          // The next plain turn must reset and replay the preserved history.
          this.needsFullReplay = true;
        }
      }
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Send a tool-result turn. The declaring assistant tool call and the
   * pending result are both included in the full history passed to
   * `chatSessionContinueTool`.
   *
   * Rejects if the prior assistant turn emitted more than one `ok`
   * tool call: the chat-session API only supports exactly one tool
   * call per assistant turn because each `sendToolResult` dispatch
   * immediately re-opens the assistant turn, so responding to the
   * remaining calls would interleave new assistant replies between
   * the results and corrupt the conversation structure. Callers that
   * hit this must tighten the prompt / tool spec or reset the
   * session.
   *
   * `isError` is the structured tool-error signal. When `true`, the
   * native renderer prepends a short, model-facing error marker to
   * `content` inside the wire-format tool block so the model
   * receives a clear text-level cue that the tool result represents
   * a failure. The structured field is stored verbatim on the
   * appended `{ role: 'tool', ... }` history entry so cold-replay
   * (image-change restart, `startFromHistory*`, server-side
   * `SessionRegistry` cache-miss rebuild) re-renders the marker
   * consistently with the live turn. Defaults to `undefined` (no
   * marker). Pass through verbatim — we do NOT infer error from
   * `content`.
   *
   * Appends a `{ role: 'tool', ... }` message to history on success.
   */
  async sendToolResult(
    toolCallId: string,
    content: string,
    opts: { isError?: boolean; images?: Uint8Array[]; config?: ChatConfig; signal?: AbortSignal } = {},
  ): Promise<ChatResult> {
    if (this.inFlight) {
      throw new Error('ChatSession: concurrent send() not allowed; await the previous call first');
    }
    this.assertCanSendToolResult('sendToolResult');
    this.inFlight = true;
    try {
      const { isError, images, config, signal } = opts;
      const mergedConfig = this.mergeConfig(config);
      const hasImages = images != null && images.length > 0;
      const toolMsg: ChatMessage = {
        role: 'tool',
        content,
        toolCallId,
        isError,
        ...(hasImages ? { images } : {}),
      };
      // A cold native session (turnCount===0), a recovery replay, or a tool
      // result carrying image(s) cannot delta against the live cache (native
      // `TurnKind::Continue` rejects media-bearing pending messages with
      // `IMAGE_CHANGE_REQUIRES_SESSION_RESTART:`). Route through the cold
      // start path so the full history plus this tool message (including any
      // attached images) is rendered and `lastImagesKey` is updated on commit.
      if (this.turnCount === 0 || this.needsFullReplay || hasImages) {
        return await this.replayToolResultThroughStartPath(toolMsg, mergedConfig, signal);
      }
      const pendingHistory = this.historyWithPending(toolMsg);
      const constrainedConfig = await this.constrainToContextCapacity(pendingHistory, mergedConfig);
      try {
        const result = await this.runNonStreamingNative(
          'continueTool',
          pendingHistory,
          withReplayReasoning(constrainedConfig, this.model),
          signal,
        );
        this.history.push({ role: 'tool', content, toolCallId, isError });
        this.history.push(
          buildAssistantMessage(
            result.text,
            result.toolCalls,
            result.thinking,
            result.thinkingEnabled,
            result.rawText,
            this.model.replaysAssistantRawText?.() === true,
          ),
        );
        this.turnCount++;
        this.commitActiveTools(constrainedConfig);
        this.recordToolCallFanout(result.toolCalls);
        return publicChatResult(result, constrainedConfig);
      } catch (err) {
        if (!isMediaHeldRestartError(err)) {
          this.needsFullReplay = true;
          throw err;
        }
        // The native session holds media KV (gemma4 after an image/audio
        // turn) and refused the tool-result delta. Transparently replay
        // the full conversation through the cold start path. The prior
        // media turn already lives in `this.history`, so the start path
        // re-renders it; the trailing-media keys keep
        // `lastImagesKey`/`lastAudioKey` consistent across the replay.
        // The delta path threw before pushing the tool message, so the
        // restart core pushes it — `isError` rides on that message so the
        // wire-format error marker is re-rendered, and a tool result
        // always follows >=1 prior turn so `isFirstTurn` is false.
        return await this.replayToolResultThroughStartPath(toolMsg, constrainedConfig, signal);
      }
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Cold-replay a tool result through the start path: re-render the
   * full preserved history (including the prior media turn and the
   * unresolved tool-call assistant turn) plus this tool message. Used
   * when the native session is cold (turnCount===0 — e.g. after an
   * interrupted media-held replay rolled the cache back), when a tool
   * result carries images, and by the media-held rejection catch.
   * `mediaChanged=true` forces a native cache invalidation so the prefill
   * starts from a guaranteed-clean owner; `isFirstTurn=false` because a
   * tool result always follows a prior tool-call turn.
   */
  private async replayToolResultThroughStartPath(
    toolMsg: ChatMessage,
    config: ChatConfig,
    signal?: AbortSignal,
  ): Promise<ChatResult> {
    return await this.runStartPathWithMessage(toolMsg, true, false, config, signal);
  }

  /**
   * Streaming variant of {@link ChatSession#sendToolResult}.
   *
   * `isError` mirrors the non-streaming entry point — when `true`,
   * the native renderer prepends a short, model-facing error marker
   * to `content` inside the wire-format tool block. The structured
   * field is stored verbatim on the appended `{ role: 'tool', ... }`
   * history entry so cold-replay re-renders the marker consistently
   * with the live streaming turn.
   */
  async *sendToolResultStream(
    toolCallId: string,
    content: string,
    opts: { isError?: boolean; images?: Uint8Array[]; config?: ChatConfig; signal?: AbortSignal } = {},
  ): AsyncGenerator<ChatStreamEvent> {
    if (this.inFlight) {
      throw new Error('ChatSession: concurrent send() not allowed; await the previous call first');
    }
    this.assertCanSendToolResult('sendToolResultStream');
    this.inFlight = true;
    try {
      const { isError, images, config, signal } = opts;
      const mergedConfig = this.mergeConfig(config);
      const hasImages = images != null && images.length > 0;
      const toolMsg: ChatMessage = {
        role: 'tool',
        content,
        toolCallId,
        isError,
        ...(hasImages ? { images } : {}),
      };
      // Mirror `sendToolResult`: a cold session, recovery replay, or
      // image-bearing tool result routes through the cold start stream so the
      // full history plus this tool message (including any attached images) is
      // rendered and `lastImagesKey` is updated on commit.
      if (this.turnCount === 0 || this.needsFullReplay || hasImages) {
        yield* this.replayToolResultThroughStartStreamPath(toolMsg, mergedConfig, signal);
        return;
      }
      const pendingHistory = this.historyWithPending(toolMsg);
      const constrainedConfig = await this.constrainToContextCapacity(pendingHistory, mergedConfig);
      let sawFinal = false;
      let accumulated = '';
      let accumulatedVisible = '';
      let finalRaw: string | null = null;
      let finalReplayRaw: string | null = null;
      let finalTextAuthoritative: boolean | undefined;
      let finalToolCalls: readonly ToolCallResult[] | undefined;
      let finalThinking: string | null = null;
      let finalThinkingEnabled = false;
      // Set when the media-held rejection re-routes this tool turn
      // through the cold start stream. The replay path owns the history
      // push, turnCount increment, and media-key rehydration, so the
      // commit `finally` below must NOT also fire.
      let delegated = false;
      try {
        try {
          for await (const event of this.model.chatStreamSessionContinueTool(
            pendingHistory,
            withReplayReasoning(constrainedConfig, this.model),
            signal,
          )) {
            if (event.done) {
              if (event.finishReason !== 'error') {
                sawFinal = true;
                finalRaw = event.text;
                finalReplayRaw = event.rawText;
                finalTextAuthoritative = (event as ReplayCaptureStreamEvent).textAuthoritative;
                finalToolCalls = event.toolCalls;
                finalThinking = event.thinking;
                finalThinkingEnabled = event.thinkingEnabled;
              }
            } else {
              accumulated += event.text;
              if (event.isReasoning !== true) {
                accumulatedVisible += event.text;
              }
            }
            const publicEvent = publicStreamEvent(event, constrainedConfig);
            if (publicEvent !== null) yield publicEvent;
          }
        } catch (err) {
          // The native session holds media KV (gemma4 after an image/audio
          // turn) and refused the tool-result delta. The streaming bridge
          // re-throws that rejection on the first iteration, BEFORE any
          // chunk is emitted — the native guard fires ahead of any
          // prefill, so `!sawFinal && accumulated === ''` is guaranteed
          // here. Replay the full conversation through the cold start
          // stream with the pending tool message; `isError` rides on it so
          // the wire-format error marker is re-rendered. Any non-prefix
          // error, or any error after tokens were already emitted, must
          // propagate unchanged.
          if (!isMediaHeldRestartError(err) || sawFinal || accumulated !== '') {
            throw err;
          }
          delegated = true;
          yield* this.replayToolResultThroughStartStreamPath(toolMsg, constrainedConfig, signal);
          return;
        }
      } finally {
        // finally runs for normal completion, mid-stream throw,
        // caller `break` (iterator.return() short-circuits the yield),
        // and error-finish chunks alike. Tool turns never touch
        // history until commit, so the rollback branch is a no-op. When
        // the media-held rejection delegated to the replay stream, that
        // path already committed (or rolled back), so this commit stays
        // off.
        if (sawFinal && !delegated) {
          this.history.push({ role: 'tool', content, toolCallId, isError });
          this.history.push(
            buildAssistantMessage(
              selectCommittedStreamText(finalRaw, accumulatedVisible, finalTextAuthoritative),
              finalToolCalls,
              finalThinking,
              finalThinkingEnabled,
              finalReplayRaw,
              this.model.replaysAssistantRawText?.() === true,
            ),
          );
          this.turnCount++;
          this.commitActiveTools(constrainedConfig);
          this.recordToolCallFanout(finalToolCalls);
        } else if (!delegated) {
          this.needsFullReplay = true;
        }
      }
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Streaming counterpart of {@link replayToolResultThroughStartPath}:
   * cold-replay a tool result through the start stream. Used by the
   * turn-0 precheck and the media-held rejection catch in
   * {@link sendToolResultStream}. The start stream owns the history
   * push, turnCount increment, and media-key rehydration; callers keep
   * `delegated`/early-return semantics so the commit `finally` stays
   * off.
   */
  private async *replayToolResultThroughStartStreamPath(
    toolMsg: ChatMessage,
    config: ChatConfig,
    signal: AbortSignal | undefined,
  ): AsyncGenerator<ChatStreamEvent> {
    yield* this.runStartStreamPathWithMessage(toolMsg, true, false, config, signal);
  }

  /**
   * Reset the session state.
   *
   * Invalidates this session's native KV state and wipes local history,
   * media keys, and turn counter so the next `send()` goes through
   * `chatSessionStart` again. Block-paged models release only this stable
   * session owner; clearing the model-wide scheduler would invalidate every
   * other live `ChatSession`. Exclusive/flat models retain the model-wide
   * `resetCaches()` barrier because they have no independently releasable
   * owner state.
   *
   * Native invalidation is async: the release/reset command is awaited so it
   * has fully drained through the model thread before this promise resolves —
   * callers that `await reset()` and
   * then start a turn keep strict command-queue ordering. Because the
   * await genuinely suspends, `reset()` RESERVES the same in-flight
   * guard as the send entry points for its whole duration: any
   * concurrent `send*()`, `reset()`, `primeHistory()`, or
   * `startFromHistory*()` on this session rejects until the reset
   * settles, so a racing turn can never commit against the pre-wipe
   * history (or have its state erased mid-commit). If native invalidation
   * rejects, no JS state is wiped and the guard is released.
   */
  async reset(): Promise<void> {
    if (this.disposed) {
      throw new Error('ChatSession: session has been disposed');
    }
    if (this.inFlight) {
      throw new Error('ChatSession: cannot reset() while a send() is in flight; await the previous call first');
    }
    this.inFlight = true;
    try {
      if (this.model.hasBlockPagedCache?.() === true && this.model.releaseCacheOwner) {
        for (const ownerId of Array.from(this.nativeCacheOwnerIds)) {
          await this.model.releaseCacheOwner(ownerId);
          this.nativeCacheOwnerIds.delete(ownerId);
        }
      } else {
        await this.model.resetCaches();
        this.nativeCacheOwnerIds.clear();
      }
      this.history = [];
      this.lastImagesKey = null;
      this.lastAudioKey = null;
      this.turnCount = 0;
      this.unresolvedOkToolCallCount = null;
      this.needsFullReplay = false;
      this.activeTools = this.defaultConfig.tools;
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Permanently dispose this JS session and release its native scheduler
   * owner. The operation is awaited and idempotent; it rejects while
   * a turn is in flight so native state cannot be torn down mid-decode.
   *
   * A caller-supplied first `cacheOwnerId` becomes this session's stable owner
   * just like the generated default. Do not share an explicit owner id between
   * independently disposed sessions: disposing either session releases that
   * owner's native scheduler state for both.
   */
  async dispose(): Promise<void> {
    if (this.disposed) return;
    if (this.inFlight) {
      throw new Error('ChatSession: cannot dispose() while a send() is in flight; await the previous call first');
    }
    this.inFlight = true;
    try {
      let firstReleaseError: unknown;
      let hadReleaseError = false;
      if (this.model.releaseCacheOwner) {
        for (const ownerId of Array.from(this.nativeCacheOwnerIds)) {
          try {
            await this.model.releaseCacheOwner(ownerId);
            this.nativeCacheOwnerIds.delete(ownerId);
          } catch (error) {
            if (!hadReleaseError) firstReleaseError = error;
            hadReleaseError = true;
          }
        }
      } else {
        this.nativeCacheOwnerIds.clear();
      }
      if (hadReleaseError) throw firstReleaseError;
      this.disposed = true;
      this.history = [];
      this.lastImagesKey = null;
      this.lastAudioKey = null;
      this.turnCount = 0;
      this.unresolvedOkToolCallCount = null;
      this.needsFullReplay = false;
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Prime the session history without running inference.
   *
   * Used by the server-side `SessionRegistry` cold-start fallback: when
   * a request arrives with a `previous_response_id` that the cache has
   * missed, the endpoint reconstructs the full conversation from the
   * `ResponseStore` and primes a fresh session with it, then calls
   * `startFromHistory()` to replay it through the native KV cache.
   *
   * Rejects if the session is in flight or has already taken a turn.
   * Replaces the internal history with a shallow copy of `messages`.
   */
  primeHistory(messages: ChatMessage[]): void {
    if (this.inFlight) {
      throw new Error('ChatSession: cannot primeHistory() while a send() is in flight');
    }
    if (this.turnCount > 0) {
      throw new Error('ChatSession: primeHistory() can only be called on a fresh session (turn 0)');
    }
    this.history = messages.slice();
    // Derive the unresolved-tool-call guard from the trailing assistant
    // turn in the primed history so an immediately-post-prime session
    // exposes the same `pendingUnresolvedToolCallCount` state a live
    // session would have been in at that point of the conversation.
    // This lets the server endpoint layer (and any other caller)
    // pre-check the guard before starting cold replay and route around
    // unresolved turns instead of letting `startFromHistory*()` blindly
    // advance past them. The flag is reset on commit in both sync and
    // streaming start-from-history paths based on the new assistant
    // reply, which is the correct semantics for the post-replay current
    // position.
    this.unresolvedOkToolCallCount = this.computeTrailingAssistantUnresolvedToolCallCount();
    // lastImagesKey stays null until startFromHistory() / send() runs —
    // the trailing-images hydration happens at commit time.
  }

  /**
   * Run a cold-start `chatSessionStart` using the currently primed
   * history.
   *
   * Intended pairing with {@link primeHistory}: call
   * `primeHistory(fullHistory)` first, then `startFromHistory()` to
   * replay the conversation through the native chat-session API. The
   * final history entry must be a user or tool turn — this is what the
   * native side treats as the "current input" to generate against.
   *
   * Pushes the assistant reply onto the history, advances `turnCount`
   * to 1, and computes `lastImagesKey` from the most recent user
   * message that carries images (so subsequent text-only continues
   * stay on the delta path, and subsequent image turns correctly
   * trigger restart).
   */
  async startFromHistory(config?: ChatConfig, opts: { signal?: AbortSignal } = {}): Promise<ChatResult> {
    if (this.inFlight) {
      throw new Error('ChatSession: cannot startFromHistory() while a send() is in flight');
    }
    if (this.turnCount > 0) {
      throw new Error('ChatSession: startFromHistory() can only be called on a fresh session');
    }
    if (this.history.length === 0) {
      throw new Error('ChatSession: startFromHistory() requires a primed history');
    }
    this.inFlight = true;
    try {
      const mergedConfig = this.mergeConfig(config);
      const historySnapshot = this.history.slice();
      const constrainedConfig = await this.constrainToContextCapacity(historySnapshot, mergedConfig);
      const result = await this.runNonStreamingNative(
        'start',
        historySnapshot,
        withReplayReasoning(constrainedConfig, this.model),
        opts.signal,
      );
      this.history.push(
        buildAssistantMessage(
          result.text,
          result.toolCalls,
          result.thinking,
          result.thinkingEnabled,
          result.rawText,
          this.model.replaysAssistantRawText?.() === true,
        ),
      );
      this.turnCount++;
      this.needsFullReplay = false;
      this.lastImagesKey = this.computeTrailingImagesKey();
      this.lastAudioKey = this.computeTrailingAudioKey();
      this.commitActiveTools(constrainedConfig);
      this.recordToolCallFanout(result.toolCalls);
      return publicChatResult(result, constrainedConfig);
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Streaming counterpart to {@link startFromHistory}.
   *
   * Iterates `model.chatStreamSessionStart(history.slice(), config)`,
   * accumulates text, and only commits history + `turnCount` +
   * `lastImagesKey` in the `finally` block when a successful terminal
   * chunk was observed (`done: true` with non-error finishReason).
   * Because history is primed (not appended to), rollback on failure
   * is a no-op: the primed state stays intact so the caller can retry.
   */
  async *startFromHistoryStream(
    config?: ChatConfig,
    signal?: AbortSignal,
    control: ChatStreamControl = { read: null, stop: null },
  ): AsyncGenerator<ChatStreamEvent> {
    if (this.inFlight) {
      throw new Error('ChatSession: cannot startFromHistoryStream() while a send() is in flight');
    }
    if (this.turnCount > 0) {
      throw new Error('ChatSession: startFromHistoryStream() can only be called on a fresh session');
    }
    if (this.history.length === 0) {
      throw new Error('ChatSession: startFromHistoryStream() requires a primed history');
    }
    this.inFlight = true;
    const active = { control, cut: null as string | null };
    this.activeStop = active;
    try {
      const mergedConfig = this.mergeConfig(config);
      const historySnapshot = this.history.slice();
      const constrainedConfig = await this.constrainToContextCapacity(historySnapshot, mergedConfig);
      let sawFinal = false;
      let accumulated = '';
      let accumulatedVisible = '';
      let finalRaw: string | null = null;
      let finalReplayRaw: string | null = null;
      let finalTextAuthoritative: boolean | undefined;
      let finalToolCalls: readonly ToolCallResult[] | undefined;
      let finalThinking: string | null = null;
      let finalThinkingEnabled = false;
      try {
        for await (const event of this.model.chatStreamSessionStart(
          historySnapshot,
          withReplayReasoning(constrainedConfig, this.model),
          signal,
          control,
        )) {
          if (event.done) {
            if (event.finishReason !== 'error') {
              sawFinal = true;
              finalRaw = event.text;
              finalReplayRaw = event.rawText;
              finalTextAuthoritative = (event as ReplayCaptureStreamEvent).textAuthoritative;
              finalToolCalls = event.toolCalls;
              finalThinking = event.thinking;
              finalThinkingEnabled = event.thinkingEnabled;
            }
          } else {
            accumulated += event.text;
            if (event.isReasoning !== true) {
              accumulatedVisible += event.text;
            }
          }
          const publicEvent = publicStreamEvent(event, constrainedConfig);
          if (publicEvent === null) continue;
          // Splash `NativeBackend._finalize`: a stopped turn reports reason
          // "stop", its text ends at the match, and no call counts as made.
          if (publicEvent.done && active.cut !== null) {
            yield { ...publicEvent, text: active.cut, toolCalls: [], finishReason: 'stop' };
          } else {
            yield publicEvent;
          }
        }
      } finally {
        // finally runs on normal completion, mid-stream throw, caller
        // `break` (iterator.return() short-circuits the yield), and
        // error-finish chunks alike. The primed history is only
        // mutated on a successful commit — on any non-success exit,
        // the primed state is left intact so the caller can retry.
        if (sawFinal && active.cut !== null) {
          const rawCut =
            this.model.replaysAssistantRawText?.() === true
              ? cutRawText(finalReplayRaw, accumulatedVisible, active.cut)
              : null;
          this.history.push(
            buildAssistantMessage(active.cut, undefined, finalThinking, finalThinkingEnabled, rawCut, rawCut !== null),
          );
          this.turnCount++;
          this.needsFullReplay = true;
          this.lastImagesKey = this.computeTrailingImagesKey();
          this.lastAudioKey = this.computeTrailingAudioKey();
          this.commitActiveTools(constrainedConfig);
          this.recordToolCallFanout(undefined);
        } else if (sawFinal) {
          this.history.push(
            buildAssistantMessage(
              selectCommittedStreamText(finalRaw, accumulatedVisible, finalTextAuthoritative),
              finalToolCalls,
              finalThinking,
              finalThinkingEnabled,
              finalReplayRaw,
              this.model.replaysAssistantRawText?.() === true,
            ),
          );
          this.turnCount++;
          this.needsFullReplay = false;
          this.lastImagesKey = this.computeTrailingImagesKey();
          this.lastAudioKey = this.computeTrailingAudioKey();
          this.commitActiveTools(constrainedConfig);
          this.recordToolCallFanout(finalToolCalls);
        }
      }
    } finally {
      this.activeStop = null;
      this.inFlight = false;
    }
  }

  // -------------------------------------------------------------------
  // Internal helpers
  // -------------------------------------------------------------------

  /**
   * Dispatch one non-streaming native turn through the public AbortSignal
   * surface (H2). The model wrapper owns the attach-race-safe translation
   * from AbortSignal to the lower-level native operation handle; ChatSession
   * never exposes that two-phase primitive to callers.
   *
   * Callers sit inside the entry points' existing try/finally blocks,
   * so a rejection here releases `inFlight` and (on the delta paths)
   * sets `needsFullReplay` exactly like any other native failure.
   */
  private async runNonStreamingNative(
    kind: 'start' | 'continue' | 'continueTool',
    messages: ChatMessage[],
    config: ChatConfig,
    signal: AbortSignal | undefined,
  ): Promise<ChatResult> {
    const model = this.model;
    if (signal?.aborted === true) throw new Error('chat session cancelled');
    if (kind === 'start') {
      return signal == null
        ? await model.chatSessionStart(messages, config)
        : await model.chatSessionStart(messages, config, signal);
    }
    if (kind === 'continue') {
      return signal == null
        ? await model.chatSessionContinue(messages, config)
        : await model.chatSessionContinue(messages, config, signal);
    }
    return signal == null
      ? await model.chatSessionContinueTool(messages, config)
      : await model.chatSessionContinueTool(messages, config, signal);
  }

  /**
   * Gate plain-text continuation entry points (`send`, `sendStream`)
   * on the tool-call resolution invariant. Any outstanding `ok` tool
   * call from the prior assistant turn — single or multi — makes a
   * plain text continuation unsafe: the native chat-session API
   * re-opens the assistant turn on each continue, so a new user delta
   * would weave a fresh user message between the assistant's
   * `tool_call` and any response, orphaning the call. Callers must
   * resolve outstanding calls via `sendToolResult*()` (single-call
   * case) or re-enter via `reset()` + `primeHistory()` +
   * `startFromHistory()` with a resolved conversation (multi-call
   * fan-out). `reset()` clears the flag and `startFromHistory*`
   * overwrites it via `recordToolCallFanout` on the new response, so
   * legitimate recovery paths are unaffected.
   */
  private assertCanSendPlain(entryPoint: string): void {
    const n = this.unresolvedOkToolCallCount;
    if (n !== null) {
      const plural = n === 1 ? '' : 's';
      const followUp =
        n > 1
          ? `multi-call fan-outs cannot be served one result at a time — re-enter through reset() + primeHistory() + startFromHistory() with a conversation that resolves every sibling in one atomic replay`
          : `resolve the outstanding call via sendToolResult()`;
      throw new Error(
        `ChatSession.${entryPoint}: previous assistant turn has ${n} unresolved ok tool call${plural}; ` +
          `a plain text continuation would orphan the call${plural} by weaving a new user turn between the ` +
          `assistant's tool_call and any response. ${followUp}, reset() the session, or re-enter through ` +
          `primeHistory() + startFromHistory() with a resolved conversation.`,
      );
    }
  }

  /**
   * Gate tool-result entry points (`sendToolResult`,
   * `sendToolResultStream`) on the single-tool-call-per-turn
   * invariant. Exactly one outstanding tool call is servable — that
   * is the case these methods exist for.
   *
   * Zero outstanding calls (`null`) is also unservable: without a
   * preceding assistant turn that emitted a tool call, a tool-result
   * dispatch would synthesize a `<tool_response>` delta for a call
   * that never existed, corrupting the conversation structure. The
   * native backends do not authenticate `tool_call_id` against prior
   * state — several simply append the tool-response delta verbatim —
   * so rejecting here is the only gate that prevents forged tool
   * state from reaching the model. Callers that want to start a
   * conversation on a resolved tool turn must prime an unresolved
   * single-call assistant turn via `primeHistory()` +
   * `startFromHistory()` first.
   *
   * A multi-call fan-out (`> 1`) cannot be resolved one result at a
   * time because each `sendToolResult` dispatch immediately re-opens
   * the assistant turn, so responding to the siblings would
   * interleave new assistant replies between the results.
   */
  private assertCanSendToolResult(entryPoint: string): void {
    const n = this.unresolvedOkToolCallCount;
    if (n === null) {
      throw new Error(
        `ChatSession.${entryPoint}: no outstanding ok tool call on the previous assistant turn. ` +
          `Tool-result entry points can only be called when the model has just emitted exactly one ` +
          `ok tool call that has not yet been resolved — dispatching a tool result against an empty ` +
          `or already-resolved turn would synthesize a <tool_response> delta for a call that never ` +
          `existed and corrupt the conversation structure. Call send() / sendStream() for plain user ` +
          `turns, or re-enter through primeHistory() + startFromHistory() with a conversation that ` +
          `ends on an unresolved single-call assistant turn.`,
      );
    }
    if (n > 1) {
      throw new Error(
        `ChatSession.${entryPoint}: previous assistant turn emitted ${n} ok tool calls; ` +
          `the chat-session API only supports exactly one tool call per assistant turn because each tool-result ` +
          `call immediately re-opens the assistant turn — responding to the siblings would interleave new assistant ` +
          `replies between the results. Tighten the prompt / tool spec so the model produces at most one call per ` +
          `turn, reset() the session, or re-enter through primeHistory() + startFromHistory() with a resolved ` +
          `conversation.`,
      );
    }
  }

  /**
   * Inspect a just-committed turn's tool calls and store the count of
   * `ok` entries in `unresolvedOkToolCallCount`. Any non-zero count
   * parks the session on an unresolved tool-call turn, which gates
   * the next entry point:
   *
   *   - count === 0 → flag is `null`: `send`/`sendStream` ok,
   *     `sendToolResult*` throws (no outstanding call to resolve)
   *   - count === 1 → `send`/`sendStream` throw; `sendToolResult*` ok
   *   - count >  1 → every entry point throws (fan-out unservable)
   *
   * See `assertCanSendPlain` / `assertCanSendToolResult` for the full
   * rationale.
   */
  private recordToolCallFanout(toolCalls: readonly ToolCallResult[] | undefined): void {
    const n = countOkToolCalls(toolCalls);
    this.unresolvedOkToolCallCount = n > 0 ? n : null;
  }

  /**
   * Persist the effective tools only when their turn commits successfully.
   * Preflights and failed/abandoned turns intentionally never call this.
   */
  private commitActiveTools(config: ChatConfig): void {
    if (config.tools !== undefined) {
      this.activeTools = config.tools;
    }
  }

  /**
   * Merge default + per-call config and force `reuseCache: true`.
   * The session path is a session-reuse operation by construction —
   * `reuseCache: false` on the continue path would wipe the very
   * cache the delta depends on.
   *
   * Tool resolution here is side-effect free because public capacity
   * preflights use this same merge path with owner establishment disabled.
   * Successful turn commit sites call {@link commitActiveTools} after native
   * inference finishes.
   *
   * MTP auto-default: if neither `defaultConfig` nor `overlay`
   * sets `enableMtp` AND the underlying model exposes
   * `hasMtpWeights()` returning `true` AND
   * {@link mtpAutoDefaultAllowed} agrees, set
   * `enableMtp = true` so the speculative-decode path runs out of the
   * box on MTP-capable checkpoints. An explicit `false` from either
   * source wins (the undefined-check below preserves it). This
   * duck-typed check also covers Gemma4 with an external draft
   * attached — DSpark or Google assistant (`hasMtpWeights()` reports
   * the external draft there, not in-checkpoint MTP heads).
   */
  private mergeConfig(overlay: ChatConfig | undefined, establishCacheOwner = true): ChatConfig {
    if (this.disposed) {
      throw new Error('ChatSession: session has been disposed');
    }
    const rawEffort =
      overlay?.reasoningEffort !== undefined ? overlay.reasoningEffort : this.defaultConfig.reasoningEffort;
    const effectiveEffort = this.model.normalizeReasoningEffort
      ? this.model.normalizeReasoningEffort(rawEffort)
      : rawEffort;
    const baseDefaults =
      this.nonThinkingSamplingDefaults !== undefined && isThinkingOffEffort(effectiveEffort)
        ? mergeDefined(this.defaultConfig, this.nonThinkingSamplingDefaults)
        : this.defaultConfig;
    const merged: ChatConfig = { ...baseDefaults };
    if (overlay !== undefined) {
      for (const [key, value] of Object.entries(overlay) as [string, unknown][]) {
        // Never let an explicit `{ field: undefined }` in the overlay wipe a
        // defined default, while preserving explicit `undefined` own keys when
        // no default exists.
        if (value !== undefined || (merged as Record<string, unknown>)[key] === undefined) {
          (merged as Record<string, unknown>)[key] = value;
        }
      }
    }
    if (overlay?.maxNewTokens != null && overlay.maxNewTokensIsDefault !== true) {
      delete merged.maxNewTokensIsDefault;
    } else if (overlay?.maxNewTokens == null && baseDefaults.maxNewTokensIsDefault !== true) {
      delete merged.maxNewTokensIsDefault;
    }
    merged.reuseCache = true;
    const requestedOwnerId = merged.cacheOwnerId;
    if (this.cacheOwnerId === null) {
      if (establishCacheOwner) {
        this.cacheOwnerId = requestedOwnerId === undefined || requestedOwnerId === '' ? randomUUID() : requestedOwnerId;
        merged.cacheOwnerId = this.cacheOwnerId;
        this.nativeCacheOwnerIds.add(this.cacheOwnerId);
      }
    } else if (requestedOwnerId !== undefined && requestedOwnerId !== '' && requestedOwnerId !== this.cacheOwnerId) {
      throw new Error(
        `ChatSession: cacheOwnerId cannot change after the session owner is established; create a new ChatSession for owner ${requestedOwnerId}`,
      );
    } else {
      merged.cacheOwnerId = this.cacheOwnerId;
      if (establishCacheOwner) this.nativeCacheOwnerIds.add(this.cacheOwnerId);
    }
    // Tools are part of the committed conversation state. Constructor
    // defaults seed that state, but must not overwrite a tool set committed by
    // a later successful turn. A current-call overlay is the only higher
    // precedence source; it remains provisional until a success site calls
    // commitActiveTools().
    if (overlay?.tools === undefined && this.activeTools !== undefined) {
      merged.tools = this.activeTools;
    }
    if (merged.enableMtp === undefined && mtpOnByDefault(this.model)) {
      merged.enableMtp = true;
    }
    if (this.model.normalizeReasoningEffort) {
      merged.includeReasoning = includesReasoning(merged);
      merged.reasoningEffort = this.model.normalizeReasoningEffort(merged.reasoningEffort);
    }
    return merged;
  }

  /**
   * Render the exact full prompt and constrain generation to the physical KV
   * window before native code allocates a block. Models that do not expose
   * both the tokenizer seam and a load-time context snapshot retain their
   * existing behavior.
   *
   * Every turn takes the one window the model publishes.
   *
   * The output budget follows `restOfWindowOutputBudget`, and an omitted one
   * the window's omitted-budget flag. The returned
   * config is a copy only when `maxNewTokens` or `thinkingTokenBudget` changes.
   */
  private async constrainToContextCapacity(messages: ChatMessage[], config: ChatConfig): Promise<ChatConfig> {
    if (typeof this.model.applyChatTemplate !== 'function' || typeof this.model.contextLimits !== 'function') {
      return config;
    }

    const limits = this.model.contextLimits();
    const lane = contextLane(limits);
    const omittedIsRestOfWindow = lane.omittedBudgetIsRestOfWindow;
    const capacity = Math.floor(lane.windowTokens);
    if (!Number.isSafeInteger(capacity) || capacity <= 0) {
      return config;
    }

    const promptTokens = await countPromptTokens(this.model, messages, config);
    const isDefaultBudget = config.maxNewTokensIsDefault === true;
    const requested = isDefaultBudget ? undefined : config.maxNewTokens;
    let maxOutput: number;
    if (limits.restOfWindowOutputBudget === true) {
      if (promptTokens >= capacity) {
        throw new ContextCapacityError(promptTokens, capacity, capacity - 1);
      }
      maxOutput = capacity - promptTokens;
      if (requested == null) {
        if (omittedIsRestOfWindow) {
          return { ...config, maxNewTokens: maxOutput, maxNewTokensIsDefault: true };
        }
        return maxOutput >= NATIVE_DEFAULT_MAX_NEW_TOKENS
          ? stripSynthesizedMaxNewTokens(config)
          : { ...config, maxNewTokens: maxOutput, maxNewTokensIsDefault: true };
      }
    } else {
      if (promptTokens > capacity) {
        throw new ContextCapacityError(promptTokens, capacity);
      }
      // The final sampled token is returned without another model forward, so N
      // generated tokens consume only N-1 additional KV positions.
      maxOutput = capacity - promptTokens + 1;
      if (requested == null) {
        return maxOutput >= NATIVE_DEFAULT_MAX_NEW_TOKENS
          ? stripSynthesizedMaxNewTokens(config)
          : { ...config, maxNewTokens: maxOutput, maxNewTokensIsDefault: true };
      }
    }
    const maxNewTokens = Math.min(requested, maxOutput);
    const budget = config.thinkingTokenBudget;
    if (
      budget != null &&
      Number.isSafeInteger(budget) &&
      budget > 0 &&
      Number.isSafeInteger(requested) &&
      Number.isSafeInteger(maxNewTokens) &&
      maxNewTokens > 0
    ) {
      // Splash `Frontend.chat_job`: thinking keeps its share of the
      // room the context leaves. A budget the output limit reaches first never
      // fires, so it is left as sent: an absent one would take the family's
      // effort default instead.
      const scaled = Number(
        (BigInt(budget) * BigInt(maxNewTokens)) / BigInt(Math.min(requested, budget + maxNewTokens)),
      );
      if (scaled < maxNewTokens && scaled !== budget) {
        return stripDefaultMaxNewTokensFlag({ ...config, maxNewTokens, thinkingTokenBudget: scaled });
      }
    }
    return maxNewTokens === requested
      ? stripDefaultMaxNewTokensFlag(config)
      : stripDefaultMaxNewTokensFlag({ ...config, maxNewTokens });
  }

  /** Full history that a pending user/tool turn would render, without mutation. */
  private historyWithPending(pending: ChatMessage): ChatMessage[] {
    const messages = this.history.slice();
    if (messages.length === 0 && this.system != null) {
      messages.push({ role: 'system', content: this.system });
    }
    messages.push(pending);
    return messages;
  }

  /**
   * Shared start-path logic for `send()`. Handles both the turn-0
   * first-ever-send case and the image-change mid-session restart
   * case. The image-change restart preserves prior history so the
   * native side gets the full conversation re-rendered with the new
   * image set.
   */
  private async runStartPath(
    userMessage: string,
    images: Uint8Array[] | undefined,
    audio: Uint8Array[] | undefined,
    mediaChanged: boolean,
    isFirstTurn: boolean,
    config: ChatConfig,
    signal?: AbortSignal,
  ): Promise<ChatResult> {
    const userMsg = this.buildUserMessage(userMessage, images, audio);
    return await this.runStartPathWithMessage(userMsg, mediaChanged, isFirstTurn, config, signal);
  }

  /**
   * Core of {@link runStartPath} that takes a PRE-BUILT pending
   * `ChatMessage` (user or tool) instead of building a user message
   * itself. The cold-restart catch in `sendToolResult()` replays the
   * conversation through this core with a pending `{ role: 'tool', ... }`
   * message so the tool-result turn is re-rendered against the full
   * history without duplicating the start-path bookkeeping.
   */
  private async runStartPathWithMessage(
    pendingMessage: ChatMessage,
    mediaChanged: boolean,
    isFirstTurn: boolean,
    config: ChatConfig,
    signal?: AbortSignal,
  ): Promise<ChatResult> {
    // Capture pre-state so the restart can be rolled back if the
    // native call fails. The media-change branch releases this owner's caches
    // BEFORE we know whether the new prefill will succeed, so on failure we
    // also have to drop turnCount + lastImagesKey/lastAudioKey to force the
    // next call to re-route through the start path (rather than a delta
    // continue against released caches).
    const wasMediaChangeRestart = mediaChanged && !isFirstTurn;
    const historyLenBefore = this.history.length;

    // Capacity validation must happen before `prepareStartPath()` because a
    // media-change restart releases native owner state. A rejected oversized
    // prompt is a request error and must leave both JS history and native state
    // intact.
    const constrainedConfig = await this.constrainToContextCapacity(this.historyWithPending(pendingMessage), config);

    await this.prepareStartPath(mediaChanged, isFirstTurn, constrainedConfig.cacheOwnerId);
    this.history.push(pendingMessage);
    try {
      // Pass a shallow snapshot so later pushes to `this.history`
      // (e.g. the assistant reply below) don't retroactively mutate
      // what the native side / any mock observed as its `messages`
      // argument.
      const result = await this.runNonStreamingNative(
        'start',
        this.history.slice(),
        withReplayReasoning(constrainedConfig, this.model),
        signal,
      );
      this.history.push(
        buildAssistantMessage(
          result.text,
          result.toolCalls,
          result.thinking,
          result.thinkingEnabled,
          result.rawText,
          this.model.replaysAssistantRawText?.() === true,
        ),
      );
      this.turnCount++;
      this.needsFullReplay = false;
      // The start path always re-renders the FULL preserved history, so the
      // post-restart sticky keys are the trailing media keys of that history,
      // not the single-turn literal args. A restart driven by a change in only
      // one modality (e.g. an audio-only turn after an earlier image turn)
      // would otherwise null the untouched modality's key even though that
      // media is still live in the native cache, causing a later same-media
      // turn to be mis-detected as a change and replayed twice.
      this.lastImagesKey = this.computeTrailingImagesKey();
      this.lastAudioKey = this.computeTrailingAudioKey();
      this.commitActiveTools(constrainedConfig);
      this.recordToolCallFanout(result.toolCalls);
      return publicChatResult(result, constrainedConfig);
    } catch (err) {
      // Roll back: drop the tentative user push so history stays
      // consistent with turnCount.
      this.history.length = historyLenBefore;
      if (wasMediaChangeRestart) {
        // This owner's caches were released by prepareStartPath() but the new prefill
        // failed. Force the next call to re-route through the start
        // path with the (preserved) prior history.
        this.turnCount = 0;
        this.lastImagesKey = null;
        this.lastAudioKey = null;
      }
      throw err;
    }
  }

  /** Streaming counterpart to {@link runStartPath}. */
  private async *runStartStreamPath(
    userMessage: string,
    images: Uint8Array[] | undefined,
    audio: Uint8Array[] | undefined,
    mediaChanged: boolean,
    isFirstTurn: boolean,
    config: ChatConfig,
    signal: AbortSignal | undefined,
  ): AsyncGenerator<ChatStreamEvent> {
    const userMsg = this.buildUserMessage(userMessage, images, audio);
    yield* this.runStartStreamPathWithMessage(userMsg, mediaChanged, isFirstTurn, config, signal);
  }

  /**
   * Streaming counterpart to {@link runStartPathWithMessage}: replays
   * through the cold start stream from a PRE-BUILT pending
   * `ChatMessage`. The cold-restart catch in `sendToolResultStream()`
   * delegates here with a pending `{ role: 'tool', ... }` message.
   */
  private async *runStartStreamPathWithMessage(
    pendingMessage: ChatMessage,
    mediaChanged: boolean,
    isFirstTurn: boolean,
    config: ChatConfig,
    signal: AbortSignal | undefined,
  ): AsyncGenerator<ChatStreamEvent> {
    // Capture pre-state so any non-successful exit can roll back.
    // See `runStartPath` for the full rationale.
    const wasMediaChangeRestart = mediaChanged && !isFirstTurn;
    const historyLenBefore = this.history.length;

    // See the sync start path: reject before a media restart can release native
    // owner state, and make the output budget explicit before allocating KV blocks.
    const constrainedConfig = await this.constrainToContextCapacity(this.historyWithPending(pendingMessage), config);

    await this.prepareStartPath(mediaChanged, isFirstTurn, constrainedConfig.cacheOwnerId);
    // Stage the pending message on the pending history BEFORE the
    // stream starts — the native call reads it synchronously via
    // `model.chatStreamSessionStart(history, config)`.
    this.history.push(pendingMessage);

    let sawFinal = false;
    let accumulated = '';
    let accumulatedVisible = '';
    let finalRaw: string | null = null;
    let finalReplayRaw: string | null = null;
    let finalTextAuthoritative: boolean | undefined;
    let finalToolCalls: readonly ToolCallResult[] | undefined;
    let finalThinking: string | null = null;
    let finalThinkingEnabled = false;
    // Snapshot the history before dispatch — see `runStartPath` for
    // the rationale.
    const historySnapshot = this.history.slice();
    try {
      for await (const event of this.model.chatStreamSessionStart(
        historySnapshot,
        withReplayReasoning(constrainedConfig, this.model),
        signal,
      )) {
        if (event.done) {
          if (event.finishReason !== 'error') {
            sawFinal = true;
            finalRaw = event.text;
            finalReplayRaw = event.rawText;
            finalTextAuthoritative = (event as ReplayCaptureStreamEvent).textAuthoritative;
            finalToolCalls = event.toolCalls;
            finalThinking = event.thinking;
            finalThinkingEnabled = event.thinkingEnabled;
          }
        } else {
          accumulated += event.text;
          if (event.isReasoning !== true) {
            accumulatedVisible += event.text;
          }
        }
        const publicEvent = publicStreamEvent(event, constrainedConfig);
        if (publicEvent !== null) yield publicEvent;
      }
    } finally {
      // finally runs in ALL termination paths: normal completion,
      // mid-stream throw, caller `break` (which calls
      // `iterator.return()` on the generator and short-circuits the
      // suspended `yield`, skipping any post-loop code), and
      // error-finish chunks. The unified commit-or-rollback below
      // makes restart fully transactional regardless of how the
      // generator was wound down. Mid-stream throws still propagate
      // naturally — finally runs first, then the error continues up.
      if (sawFinal) {
        this.history.push(
          buildAssistantMessage(
            selectCommittedStreamText(finalRaw, accumulatedVisible, finalTextAuthoritative),
            finalToolCalls,
            finalThinking,
            finalThinkingEnabled,
            finalReplayRaw,
            this.model.replaysAssistantRawText?.() === true,
          ),
        );
        this.turnCount++;
        this.needsFullReplay = false;
        // The start path always re-renders the FULL preserved history, so the
        // post-restart sticky keys are the trailing media keys of that history,
        // not the single-turn literal args. A restart driven by a change in only
        // one modality (e.g. an audio-only turn after an earlier image turn)
        // would otherwise null the untouched modality's key even though that
        // media is still live in the native cache, causing a later same-media
        // turn to be mis-detected as a change and replayed twice.
        this.lastImagesKey = this.computeTrailingImagesKey();
        this.lastAudioKey = this.computeTrailingAudioKey();
        this.commitActiveTools(constrainedConfig);
        this.recordToolCallFanout(finalToolCalls);
      } else {
        // Roll back: drop the tentative user push so history stays
        // consistent with turnCount.
        this.history.length = historyLenBefore;
        if (wasMediaChangeRestart) {
          // This owner's caches were released by prepareStartPath() but the new
          // prefill never reached a successful done:true. Force the
          // next call to re-route through the start path with the
          // preserved prior history.
          this.turnCount = 0;
          this.lastImagesKey = null;
          this.lastAudioKey = null;
        }
      }
    }
  }

  /**
   * Shared pre-start bookkeeping for both `send()` and `sendStream()`:
   *
   *   - On an image-change restart (turn >= 1), release this session's native
   *     cache owner so the new image set gets a fresh prefill without wiping
   *     concurrently live owners. History is
   *     intentionally preserved — `chatSessionStart` receives the full
   *     accumulated conversation plus the new user turn so the jinja
   *     render walks every prior turn and every prior image again
   *     (see plan's Turn 3 example: "full jinja on 3-turn history +
   *     image B"). `lastImagesKey` will be overwritten by the
   *     successful start path right after, and `turnCount` is
   *     incremented by the start path the same way as for any other
   *     turn.
   *   - On a fresh / reset history, re-inject the system prompt.
   */
  private async prepareStartPath(
    mediaChanged: boolean,
    isFirstTurn: boolean,
    cacheOwnerId: string | undefined,
  ): Promise<void> {
    if (mediaChanged && !isFirstTurn) {
      // Await owner release so it has drained through the model thread before
      // the replacement start is enqueued. This is deliberately owner-scoped
      // on continuously batched models: a model-wide reset would invalidate
      // unrelated live ChatSessions. Third-party/exclusive models predating
      // the owner lifecycle retain the full-reset fallback.
      if (this.model.hasBlockPagedCache?.() === true && this.model.releaseCacheOwner && cacheOwnerId) {
        await this.model.releaseCacheOwner(cacheOwnerId);
      } else {
        await this.model.resetCaches();
      }
    }
    if (this.history.length === 0 && this.system != null) {
      this.history.push({ role: 'system', content: this.system });
    }
  }

  /** Build a user `ChatMessage` with or without attached images/audio. */
  private buildUserMessage(
    userMessage: string,
    images: Uint8Array[] | undefined,
    audio: Uint8Array[] | undefined,
  ): ChatMessage {
    const msg: ChatMessage = { role: 'user', content: userMessage };
    if (images && images.length > 0) msg.images = images;
    if (audio && audio.length > 0) msg.audio = audio;
    return msg;
  }

  /**
   * Walk the history backward to find the most recent user message
   * with images and return its SHA-256 key. Used by
   * {@link startFromHistory} and {@link startFromHistoryStream} to
   * hydrate `lastImagesKey` after a cold replay, so subsequent delta
   * continues correctly detect image changes.
   */
  private computeTrailingImagesKey(): string | null {
    for (let i = this.history.length - 1; i >= 0; i--) {
      const msg = this.history[i];
      if ((msg?.role === 'user' || msg?.role === 'tool') && msg.images && msg.images.length > 0) {
        return computeByteListKey(msg.images);
      }
    }
    return null;
  }

  /**
   * Audio counterpart of {@link computeTrailingImagesKey}: walk history
   * backward to the most recent user message carrying audio and return its
   * SHA-256 key, so a cold replay hydrates `lastAudioKey` correctly.
   */
  private computeTrailingAudioKey(): string | null {
    for (let i = this.history.length - 1; i >= 0; i--) {
      const msg = this.history[i];
      if (msg?.role === 'user' && msg.audio && msg.audio.length > 0) {
        return computeByteListKey(msg.audio);
      }
    }
    return null;
  }

  /**
   * Derive the post-prime value of `unresolvedOkToolCallCount` from
   * the primed history. Walks backward to the most recent assistant
   * turn, then walks forward from that assistant to the end of history
   * subtracting any `tool:` message that references one of the turn's
   * `call_id`s. A fully-resolved history (every outstanding id matched
   * by a sibling `tool:` message) returns `null`; any leftover count is
   * the number of still-unresolved tool calls.
   *
   * Matches the runtime `recordToolCallFanout` semantics on the hot
   * path: zero unresolved → `null` (no pending obligation); one →
   * `1` (servable via `sendToolResult*()` only); two or more → the
   * count itself (unservable fan-out — must be resolved via cold
   * replay). The distinction between "ok" vs. other statuses only
   * exists in the live `ToolCallResult[]` emitted by the native side —
   * the persisted `ChatMessage.toolCalls` on an assistant message only
   * carries successfully parsed calls (i.e. what would have been "ok"
   * in the original live turn), so counting the array length is
   * equivalent. Tool calls whose `id` is missing or empty can't be
   * matched against subsequent `tool_call_id`s, so in that case we
   * fall back to returning the raw `calls.length` (err safe).
   */
  private computeTrailingAssistantUnresolvedToolCallCount(): number | null {
    let assistantIdx = -1;
    for (let i = this.history.length - 1; i >= 0; i--) {
      if (this.history[i]?.role === 'assistant') {
        assistantIdx = i;
        break;
      }
    }
    if (assistantIdx === -1) return null;

    const assistant = this.history[assistantIdx]!;
    const calls = assistant.toolCalls ?? [];
    if (calls.length === 0) return null;

    const outstanding = new Set<string>();
    let missingIdCount = 0;
    for (const tc of calls) {
      if (typeof tc.id === 'string' && tc.id.length > 0) {
        outstanding.add(tc.id);
      } else {
        missingIdCount++;
      }
    }
    // Untracked calls (no id) can't be matched against resolutions —
    // err safe by reporting the raw count.
    if (missingIdCount > 0) return calls.length;

    for (let j = assistantIdx + 1; j < this.history.length; j++) {
      const msg = this.history[j];
      if (msg?.role === 'tool' && typeof msg.toolCallId === 'string' && msg.toolCallId.length > 0) {
        outstanding.delete(msg.toolCallId);
      }
    }
    return outstanding.size > 0 ? outstanding.size : null;
  }
}
