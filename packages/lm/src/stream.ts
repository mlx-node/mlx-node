import { existsSync } from 'node:fs';
import { join } from 'node:path';

import {
  DeepseekV41Model as DeepseekV41ModelNative,
  FishOmniModel as FishOmniModelNative,
  Gemma4Model as Gemma4ModelNative,
  HyV4FlashModel as HyV4FlashModelNative,
  Inkling2Model as Inkling2ModelNative,
  K2HorizonModel as K2HorizonModelNative,
  Lfm2Model as Lfm2ModelNative,
  MuseGlimmerModel as MuseGlimmerModelNative,
  NemoChonkModel as NemoChonkModelNative,
  NemotronHModel as NemotronHModelNative,
  Qwen3Tokenizer,
  Qwen3Model as Qwen3ModelNative,
  Qwen3MoeModel as Qwen3MoeModelNative,
  Qwen35Model as Qwen35ModelNative,
  Qwen35MoeModel as Qwen35MoeModelNative,
  Qwen4ExpModel as Qwen4ExpModelNative,
} from '@mlx-node/core';
import type {
  ChatConfig,
  ChatMessage,
  ChatResult,
  ChatStreamChunk,
  ChatStreamHandle,
  ChatStreamProgress,
  PerformanceMetrics,
  PromptParts,
  ToolDefinition,
  ToolCallResult,
} from '@mlx-node/core';

import type { SessionCapableModel } from './chat-session.js';
import { FAMILY_ROWS, type ChatFamilyId, type FamilyStreamOpts } from './family-data.js';
import { getLoadedModelPath, modelPathsForTokenizers } from './model-path.js';

export { getLoadedModelPath };

interface FlowControlStreamHandle extends Omit<ChatStreamHandle, 'enableFlowControl' | 'ackEvents'> {
  enableFlowControl?(window: number): void;
  ackEvents?(count: number): void;
}

interface NativeChatSessionCall {
  cancel(): void;
  result(): Promise<ChatResult>;
}

interface NativeChatSessionOperations {
  chatSessionStart?(messages: ChatMessage[], config?: ChatConfig | null): Promise<ChatResult>;
  chatSessionContinue?(messages: ChatMessage[], config?: ChatConfig | null): Promise<ChatResult>;
  chatSessionContinueTool?(messages: ChatMessage[], config?: ChatConfig | null): Promise<ChatResult>;
  beginChatSessionStart?(messages: ChatMessage[], config?: ChatConfig | null): Promise<NativeChatSessionCall>;
  beginChatSessionContinue?(messages: ChatMessage[], config?: ChatConfig | null): Promise<NativeChatSessionCall>;
  beginChatSessionContinueTool?(messages: ChatMessage[], config?: ChatConfig | null): Promise<NativeChatSessionCall>;
}

export interface ChatStreamDelta {
  text: string;
  done: false;
  isReasoning?: boolean;
}

export interface ChatStreamFinal {
  text: string;
  done: true;
  finishReason: string;
  toolCalls: ToolCallResult[];
  thinking: string | null;
  /** Effective `enable_thinking` value passed to the model chat template. */
  thinkingEnabled: boolean;
  numTokens: number;
  promptTokens: number;
  reasoningTokens: number;
  rawText: string;
  /**
   * Native token-aware reasoning-redacted raw output. ChatSession uses this
   * when it captures full reasoning internally for deterministic replay while
   * keeping `includeReasoning: false` private to the caller.
   */
  publicRawText?: string;
  /**
   * Whether terminal `text` is the complete parsed assistant content.
   * Gemma emits visible content exclusively as deltas and sets false.
   */
  textAuthoritative?: boolean;
  /**
   * Number of prompt tokens served from the reused KV-cache prefix on
   * this turn. Mirrors the `cachedTokens` field on the non-streaming
   * `ChatResult` so session-aware streaming consumers can observe
   * prefix-cache reuse without round-tripping to the non-streaming
   * path.
   *
   * The native `ChatStreamChunk` surfaces `cachedTokens` on the
   * terminal (`done == true`) chunk for every streaming entry point
   * (Qwen3, Qwen3.5 Dense / MoE, LFM2, Gemma4, Muse-Glimmer,
   * Nemotron-H, K2-Horizon, QianfanOCR) — start-path
   * chunks carry the matched prefix length from
   * `verify_cache_prefix_direct`, delta-path chunks carry the reused
   * prior-history length. Non-terminal deltas carry `None` /
   * `undefined` (only the terminal chunk is authoritative).
   *
   * This field remains OPTIONAL because the bridge-level mock tests
   * (and any future in-process driver that constructs its own
   * `ChatStreamChunk`) may legitimately omit it. Consumers SHOULD
   * treat `undefined` distinctly from `0` (e.g. skip emitting
   * `X-Cached-Tokens` rather than reporting `0`); a numeric value is
   * always authoritative.
   */
  cachedTokens?: number;
  performance?: PerformanceMetrics;
  /**
   * How the thought ended (`model`, `budget`, `cycle`, `open`), the thinking
   * tokens when a cut began, the cycle period, and close tokens after the
   * thought. Copied from the terminal chunk only when the addon sends them;
   * absent means not known.
   */
  reasoningClose?: ChatStreamChunk['reasoningClose'];
  reasoningCutAt?: number;
  reasoningCyclePeriod?: number;
  reasoningStrayCloses?: number;
  /** The prompt's tokens by kind, from the terminal chunk; absent when native did not count the render. */
  promptParts?: PromptParts;
}

export type ChatStreamEvent = ChatStreamDelta | ChatStreamFinal;

/**
 * Control of the live native stream. `read` returns its progress once the
 * native handle exists. `stop` ends the native turn at the step it is running
 * as a completion (Splash `RuntimeCall.stop`); it shares cancel's latch, so
 * the first of the two wins and the other returns `false`. The stream still
 * reads on to the done chunk after a stop. Both reset to `null` when the
 * stream ends.
 */
export interface ChatStreamControl {
  read: (() => ChatStreamProgress | null) | null;
  stop: (() => boolean) | null;
}

const tokenizerPromises = new WeakMap<object, Promise<Qwen3Tokenizer>>();

type TemplateContentOrder = 'textThenMedia' | 'imagesThenText';

interface TemplateContentPolicy {
  order: TemplateContentOrder;
  /**
   * When sanitized text already contains this model-owned placeholder, keep
   * the message structured but do not synthesize additional image parts.
   */
  existingImagePlaceholder?: string;
}

interface PolicyAwareTokenizer {
  applyChatTemplate(
    messages: ChatMessage[],
    addGenerationPrompt?: boolean | null,
    tools?: ToolDefinition[] | null,
    enableThinking?: boolean | null,
    contentOrder?: TemplateContentOrder | null,
    existingImagePlaceholder?: string | null,
    reasoningEffort?: string | null,
  ): Promise<Uint32Array>;
}

function getNativeIsReasoning(chunk: ChatStreamChunk): boolean | undefined {
  return typeof chunk.isReasoning === 'boolean' ? chunk.isReasoning : undefined;
}

async function applyChatTemplateFromModelPath(
  model: object,
  messages: ChatMessage[],
  addGenerationPrompt?: boolean | null,
  tools?: ToolDefinition[] | null,
  enableThinking?: boolean | null,
  contentPolicy?: TemplateContentPolicy,
  reasoningEffort?: string | null,
): Promise<Uint32Array> {
  const modelPath = modelPathsForTokenizers.get(model);
  if (modelPath == null) {
    throw new Error('applyChatTemplate unavailable: model path was not recorded when this model was loaded');
  }
  let tokenizerPromise = tokenizerPromises.get(model);
  if (tokenizerPromise == null) {
    const primaryTokenizer = join(modelPath, 'tokenizer.json');
    const compatTokenizer = join(modelPath, 'tokenizer-compat', 'tokenizer.json');
    const tokenizerPath =
      !existsSync(primaryTokenizer) && existsSync(compatTokenizer) ? compatTokenizer : primaryTokenizer;
    tokenizerPromise = Qwen3Tokenizer.fromPretrained(tokenizerPath);
    tokenizerPromises.set(model, tokenizerPromise);
  }
  const tokenizer = await tokenizerPromise;
  if (contentPolicy == null) {
    return tokenizer.applyChatTemplate(
      messages,
      addGenerationPrompt,
      tools,
      enableThinking,
      undefined,
      undefined,
      reasoningEffort,
    );
  }
  return (tokenizer as PolicyAwareTokenizer).applyChatTemplate(
    messages,
    addGenerationPrompt,
    tools,
    enableThinking,
    contentPolicy.order,
    contentPolicy.existingImagePlaceholder,
    reasoningEffort,
  );
}

/**
 * Shared AsyncGenerator adapter for callback-based native streaming methods.
 *
 * Takes a `startCall` closure that, given the JS-side callback, dispatches
 * the underlying native stream (whatever method signature that is — the
 * closure captures `messages` / `config` / `userMessage` etc) and resolves
 * with a `ChatStreamHandle`. The generator pumps the resulting chunk queue,
 * transforms each chunk into a `ChatStreamEvent`, and calls `handle.cancel()`
 * in a `finally` block so early termination (user `break`, exception) still
 * cleans up native state.
 *
 * ## Signal-driven fast-abort
 *
 * When an optional `AbortSignal` is supplied and fires, the adapter:
 *   1. Calls `handle.cancel()` immediately so the native decode stops
 *      on the next safepoint rather than running to completion.
 *   2. Wakes the pending `waitForItem()` await by pushing a synthetic
 *      "aborted" marker into the queue and calling `notify()`. Without
 *      this wake-up the generator would stay parked on the `await`
 *      until the next native chunk arrived, which on a fast-abort
 *      path (client disconnect before first token) never happens.
 *   3. The generator sees the marker, breaks out of its loop, and the
 *      finally block runs `cancelOnce()` — which is a no-op because
 *      `triggerAbort` already set the end latch. Some
 *      backends throw on double-cancel, so routing every cancel site
 *      through `cancelOnce` keeps abort behavior deterministic.
 *
 * The finally block is also the landing site for the consumer calling
 * `.return()` on the outer generator — the existing `yield` cleanup
 * covers that case. Signal-driven abort covers the window where the
 * consumer cannot reach `.return()` because they are blocked waiting
 * for the very `yield` that `waitForItem()` is gating.
 *
 * @internal Exported so the VLM wrapper (`@mlx-node/vlm`) can reuse the
 * exact same bridge without duplicating the plumbing. Not part of the
 * public API — may change without notice.
 */
export async function* _runChatStream(
  startCall: (callback: (err: Error | null, chunk: ChatStreamChunk) => void) => Promise<ChatStreamHandle>,
  signal?: AbortSignal,
  control?: ChatStreamControl,
): AsyncGenerator<ChatStreamEvent> {
  // The native ThreadsafeFunction uses the same fixed ceiling. This JS-side
  // guard also protects handwritten/test adapters that bypass the Rust glue.
  const maxBufferedEvents = 64;
  const queue: Array<{
    chunk?: ChatStreamChunk;
    error?: Error;
    aborted?: boolean;
  }> = [];
  let resolve: (() => void) | null = null;
  let handle: FlowControlStreamHandle | null = null;
  let hasFlowControl = false;
  // Splash `RuntimeCall._request_end`: one latch for cancel and stop.
  let endKind: 'cancel' | 'stop' | null = null;
  let overflowed = false;

  const sendEnd = (): void => {
    if (handle === null || endKind === null) return;
    if (endKind === 'stop') {
      handle.stop();
      return;
    }
    try {
      handle.cancel();
    } catch {
      // Cancellation is best-effort. The distinguished backlog error below
      // remains authoritative for the consumer even if a backend throws.
    }
  };

  const requestEnd = (kind: 'cancel' | 'stop'): boolean => {
    if (endKind !== null) return false;
    endKind = kind;
    sendEnd();
    return true;
  };

  const cancelOnce = (): void => {
    requestEnd('cancel');
  };

  if (control != null) control.stop = () => requestEnd('stop');

  const waitForItem = () =>
    queue.length > 0
      ? Promise.resolve()
      : new Promise<void>((r) => {
          resolve = r;
        });

  const notify = () => {
    if (resolve) {
      const r = resolve;
      resolve = null;
      r();
    }
  };

  const callback = (err: Error | null, chunk: ChatStreamChunk) => {
    if (overflowed) return;
    // Flow-controlled native handles pace the Tokio pump via `ackEvents`, so
    // a slow SSE consumer can pause up to `DEFAULT_SSE_DRAIN_TIMEOUT_MS`
    // without tripping a premature 64-event abort. Bare mock/legacy handles
    // without flow control keep the exact 64-event ceiling.
    const effectiveLimit = hasFlowControl ? maxBufferedEvents * 4 : maxBufferedEvents;
    if (queue.length >= effectiveLimit) {
      overflowed = true;
      cancelOnce();
      // Keep the queue at its fixed ceiling while guaranteeing the consumer
      // eventually observes why the stream was cancelled.
      queue[queue.length - 1] = {
        error: new Error(`Native chat stream backlog exceeded ${effectiveLimit} buffered events`),
      };
      notify();
      return;
    }
    queue.push(err ? { error: err } : { chunk });
    notify();
  };

  handle = (await startCall(callback)) as FlowControlStreamHandle;
  hasFlowControl = typeof handle?.enableFlowControl === 'function' && typeof handle?.ackEvents === 'function';
  if (hasFlowControl) {
    handle.enableFlowControl!(maxBufferedEvents);
  }
  sendEnd();

  // Guard against double-cancel. Some native backends throw on a
  // second `cancel()`; we route every cancel site through this
  // helper so the abort path (via `triggerAbort`) and the unwind
  // path (via the `finally` block) don't cancel twice and so any
  // backend that does throw is swallowed rather than escaping as
  // an error out of an otherwise-clean early termination.
  // Signal-driven fast-abort. If the signal is already aborted at
  // attach time we still arm the listener so the synchronous abort
  // dispatch path runs below (calling `handle.cancel()` after the
  // handle is in hand, not before — there is nothing to cancel
  // pre-start). For an already-fired signal Node delivers the
  // `'abort'` event on the next microtask.
  let onAbort: (() => void) | null = null;
  if (signal != null) {
    const triggerAbort = (): void => {
      // Cancel the native side first so any work-in-flight winds
      // down ASAP. `cancelOnce` is idempotent — the finally block
      // will invoke it again after the generator unwinds, but the
      // second call becomes a no-op.
      cancelOnce();
      // Push a synthetic abort marker so the consumer-visible
      // generator breaks out of its loop at the next iteration
      // rather than waiting for a native chunk that will never
      // arrive (e.g. client disconnect before first token).
      queue.push({ aborted: true });
      notify();
    };
    if (signal.aborted) {
      // Signal already fired before we could attach — dispatch
      // synchronously so the waitForItem below resolves immediately.
      triggerAbort();
    } else {
      onAbort = triggerAbort;
      signal.addEventListener('abort', onAbort, { once: true });
    }
  }

  if (control != null) {
    const started = handle;
    control.read = () => started.progress();
  }

  try {
    loop: while (true) {
      await waitForItem();
      while (queue.length > 0) {
        const item = queue.shift()!;
        if (item.aborted) {
          // Consumer asked us to stop before the next chunk landed.
          // Break out so the finally block runs `handle.cancel()`
          // (idempotent — `triggerAbort` already called it) and the
          // consumer-side `for await` unblocks cleanly. We do NOT
          // throw an AbortError: callers (e.g. server endpoints that
          // flag client disconnect) have already decided this is not
          // an error from their perspective, just an early stop.
          break loop;
        }
        if (item.error) throw item.error;
        const chunk = item.chunk!;
        if (chunk.done) {
          if (typeof chunk.thinkingEnabled !== 'boolean') {
            throw new Error('Native terminal chat stream chunk is missing thinkingEnabled');
          }
          // The native `ChatStreamChunk` carries `cachedTokens` on the
          // terminal (`done == true`) chunk for every streaming entry
          // point. Emit it on the final event verbatim — undefined means
          // the native dispatch did not populate it (e.g. a bridge-level
          // mock or an in-process driver), in which case downstream
          // consumers treat the absence as "unknown / not plumbed" and
          // skip emitting e.g. `X-Cached-Tokens` rather than reporting a
          // fabricated `0`.
          const chunkWithCached = chunk as ChatStreamChunk & {
            cachedTokens?: number;
            publicRawText?: string;
            textAuthoritative?: boolean;
          };
          const finalEvent: ChatStreamFinal = {
            text: chunk.text,
            done: true,
            finishReason: chunk.finishReason!,
            toolCalls: chunk.toolCalls ?? [],
            thinking: chunk.thinking ?? null,
            thinkingEnabled: chunk.thinkingEnabled,
            numTokens: chunk.numTokens!,
            promptTokens: chunk.promptTokens ?? 0,
            reasoningTokens: chunk.reasoningTokens ?? 0,
            rawText: chunk.rawText!,
            performance: chunk.performance ?? undefined,
          };
          if (typeof chunkWithCached.cachedTokens === 'number') {
            finalEvent.cachedTokens = chunkWithCached.cachedTokens;
          }
          if (typeof chunkWithCached.publicRawText === 'string') {
            finalEvent.publicRawText = chunkWithCached.publicRawText;
          }
          if (typeof chunkWithCached.textAuthoritative === 'boolean') {
            finalEvent.textAuthoritative = chunkWithCached.textAuthoritative;
          }
          if (typeof chunk.reasoningClose === 'string') {
            finalEvent.reasoningClose = chunk.reasoningClose;
          }
          if (typeof chunk.reasoningCutAt === 'number') {
            finalEvent.reasoningCutAt = chunk.reasoningCutAt;
          }
          if (typeof chunk.reasoningCyclePeriod === 'number') {
            finalEvent.reasoningCyclePeriod = chunk.reasoningCyclePeriod;
          }
          if (typeof chunk.reasoningStrayCloses === 'number') {
            finalEvent.reasoningStrayCloses = chunk.reasoningStrayCloses;
          }
          if (chunk.promptParts != null) {
            finalEvent.promptParts = chunk.promptParts;
          }
          yield finalEvent;
          return;
        }
        const delta: ChatStreamDelta = { text: chunk.text, done: false };
        const isReasoning = getNativeIsReasoning(chunk);
        if (isReasoning !== undefined) {
          delta.isReasoning = isReasoning;
        }
        yield delta;
        if (hasFlowControl) {
          try {
            handle.ackEvents!(1);
          } catch {
            // Best-effort credit return; ignore if handle already torn down.
          }
        }
      }
    }
  } finally {
    if (signal != null && onAbort != null) {
      try {
        signal.removeEventListener('abort', onAbort);
      } catch {
        // removeEventListener shouldn't throw, but stay defensive —
        // a misbehaving signal must not leak out of the finally.
      }
    }
    if (control != null) {
      control.read = null;
      control.stop = null;
    }
    cancelOnce();
  }
}

/**
 * Translate the public AbortSignal API to the native two-phase cancellation
 * operation. Callers receive one ordinary Promise and use the same
 * AbortController as fetch and the streaming APIs.
 */
async function runChatSessionCall(
  startCall: () => Promise<NativeChatSessionCall>,
  signal: AbortSignal,
): Promise<ChatResult> {
  if (signal.aborted) throw new Error('chat session cancelled');
  const call = await startCall();
  let cancelled = false;
  const cancelOnce = (): void => {
    if (cancelled) return;
    cancelled = true;
    call.cancel();
  };
  signal.addEventListener('abort', cancelOnce, { once: true });
  if (signal.aborted) cancelOnce();
  try {
    return await call.result();
  } finally {
    signal.removeEventListener('abort', cancelOnce);
  }
}

// -------------------------------------------------------------------
// Generic streaming-model factory
// -------------------------------------------------------------------
//
// Every generative family (Qwen3, Qwen3.5 dense / MoE, LFM2, Gemma4,
// Muse-Glimmer, Nemotron-H, K2-Horizon, and the QianfanOCR VLM in
// `@mlx-node/vlm`) wraps its native class
// identically: capture the three callback-based session-streaming
// methods, re-expose them as `AsyncGenerator<ChatStreamEvent>`, set the
// subclass prototype in `static load`, and (for path-recording families)
// add `applyChatTemplate`. `makeStreamingModel` builds that subclass
// once so each family becomes a one-line `extends` declaration.

/**
 * The three callback-based session-streaming methods every native chat
 * class carries on its prototype (and, structurally, on its instances).
 * Used both as the native `prototype` shape and as the constructed
 * instance type so `InstanceType<NativeStreamingCtor>` resolves to the
 * full native instance surface (`generate`, `saveModel`,
 * `numParameters`, `hasMtpWeights`, …) — see {@link NativeStreamingCtor}.
 *
 * @internal Native callback streaming surface consumed by
 * {@link makeStreamingModel}.
 */
export interface NativeStreamingInstance {
  chatStreamSessionStart: (...args: never[]) => Promise<ChatStreamHandle>;
  chatStreamSessionContinue: (...args: never[]) => Promise<ChatStreamHandle>;
  chatStreamSessionContinueTool: (...args: never[]) => Promise<ChatStreamHandle>;
}

/**
 * Minimal structural shape of a native chat model constructor that the
 * factory needs: a real `new (...)` signature (so `InstanceType<C>`
 * resolves to the native instance surface and the factory return type
 * can preserve `generate`/`saveModel`/`numParameters`/… on the public
 * subclass), a `static load(path)`, and the three callback-based
 * session-streaming methods on its prototype. The native NAPI classes
 * (`Qwen35ModelNative` etc.) all satisfy this — the concrete generic
 * `C` passed at each call site carries the full per-family instance
 * type, which `InstanceType<C>` recovers.
 */
interface NativeStreamingCtor {
  // A real constructor signature so `InstanceType<C>` resolves to the
  // concrete native instance type at each call site. The native classes
  // are NAPI-constructed (no public `new`), but structurally they satisfy
  // this and the factory never actually invokes `new` on them.
  new (...args: never[]): NativeStreamingInstance;
  // The native classes resolve `load` to their own concrete instance
  // type; the factory only needs it to be an object, and the public
  // subclass return type re-narrows via `InstanceType<C>` + the
  // `SessionCapableModel` streaming overrides.
  load(modelPath: string): Promise<object>;
  prototype: NativeStreamingInstance;
}

/** Tuning knobs for {@link makeStreamingModel}. */
interface StreamingModelOptions {
  /**
   * When `true`, `static load` records the on-disk model path so the
   * generated subclass can serve `applyChatTemplate` from a lazily
   * constructed tokenizer (see {@link applyChatTemplateFromModelPath}).
   * When `false` (QianfanOCR) the path is not recorded and
   * `applyChatTemplate` is omitted.
   */
  recordModelPath: boolean;
  /**
   * Whether to attach an `applyChatTemplate` method. Defaults to
   * `recordModelPath` because the method can only work when a path was
   * recorded. Qwen3 (first-gen) records its path but keeps its native
   * tokenizer-backed implementation; pass `applyTemplate: false` to suppress
   * only the factory's path-backed replacement.
   */
  applyTemplate?: boolean;
  /**
   * Model-specific ordering for structured multimodal content parts. The
   * tokenizer applies this policy after sanitization while the checkpoint
   * Jinja template continues to own all role and wire-format tokens.
   */
  templateContentPolicy?: TemplateContentPolicy;
  /**
   * Preserve the native raw assistant bytes in session history. LFM2's
   * checkpoint template consumes reasoning inside `message.content` and does
   * not read the structured `reasoning_content` field used by Qwen/Gemma.
   */
  replayAssistantRawText?: boolean;
}

/**
 * Shared base type produced by the factory: a `SessionCapableModel`
 * whose static surface still exposes `load`. Concrete families extend
 * the returned class with an empty body so they inherit everything and
 * pick up the correct `.name` (and working `instanceof`) for free.
 */
export type StreamingModel = SessionCapableModel;

/**
 * The effective `applyTemplate` flag resolved from the options literal:
 * an explicit `applyTemplate` wins, otherwise it defaults to `recordModelPath`
 * — mirroring the runtime `opts.applyTemplate ?? recordPath`. Requires the
 * options to be inferred as a literal (the `const` type parameter below), so
 * `{ recordModelPath: true }` yields `true`, not `boolean`.
 */
type ResolvedApplyTemplate<O extends StreamingModelOptions> = O extends {
  applyTemplate: boolean;
}
  ? O['applyTemplate']
  : O['recordModelPath'];

/** @internal Method names whose callback ABI is replaced by the generator wrapper. */
export type NativeStreamingMethod = keyof NativeStreamingInstance;

type NativeSessionReplacementMethod =
  | 'chatSessionStart'
  | 'chatSessionContinue'
  | 'chatSessionContinueTool'
  | 'beginChatSessionStart'
  | 'beginChatSessionContinue'
  | 'beginChatSessionContinueTool';

type StreamingReplacementMethod<O extends StreamingModelOptions> =
  | NativeStreamingMethod
  | NativeSessionReplacementMethod
  | (ResolvedApplyTemplate<O> extends true ? 'applyChatTemplate' : never);

/**
 * Instance surface of a generated streaming wrapper. Only methods replaced at
 * runtime are removed from the native instance: the three callback streaming
 * methods, the internal operation methods, plus `applyChatTemplate` when the
 * wrapper installs its path-backed implementation. Intersecting the remaining
 * native surface with
 * `SessionCapableModel` preserves required native capabilities such as
 * `hasBlockPagedCache()` while exposing the generator streaming signatures.
 *
 * When `applyTemplate` resolves false, an existing native implementation stays
 * intact (notably Qwen3's required tokenizer-backed method), while models that
 * never had one (QianfanOCR) retain the optional structural contract.
 *
 * @internal Concrete instance type returned by {@link makeStreamingModel}.
 */
interface PathBackedApplyChatTemplate {
  applyChatTemplate(
    messages: ChatMessage[],
    addGenerationPrompt?: boolean | null,
    tools?: ToolDefinition[] | null,
    enableThinking?: boolean | null,
    reasoningEffort?: string | null,
  ): Promise<Uint32Array>;
}

export type StreamingInstance<C extends NativeStreamingCtor, O extends StreamingModelOptions> = Omit<
  InstanceType<C>,
  StreamingReplacementMethod<O>
> &
  SessionCapableModel &
  (ResolvedApplyTemplate<O> extends true ? PathBackedApplyChatTemplate : object);

/**
 * Build the streaming-model subclass for a native chat model class.
 *
 * The returned class:
 *   - captures the three native callback-based session-streaming methods
 *     from `NativeClass.prototype`,
 *   - overrides them as `async *` generators delegating to
 *     {@link _runChatStream} with identical argument plumbing (including
 *     `config ?? null`, `images`, `isError ?? null`, and the `signal`),
 *   - overrides `static load` to re-prototype the native instance onto
 *     the concrete subclass (`this`) and optionally record the path,
 *   - installs a path-backed `applyChatTemplate` when `opts.applyTemplate`
 *     (defaulting to `opts.recordModelPath`).
 *
 * @internal Exported so the VLM wrapper (`@mlx-node/vlm`) builds its
 * `QianfanOCRModel` from the same factory. Not part of the public API.
 */
export function makeStreamingModel<C extends NativeStreamingCtor, const O extends StreamingModelOptions>(
  NativeClass: C,
  opts: O,
): {
  // Preserve the native instance surface (`generate`, `batchGenerate`,
  // `saveModel`, `numParameters`, required cache-capability getters, …) while
  // replacing only the three callback streaming methods with AsyncGenerators.
  // A path-backed `applyChatTemplate` is also replaced/re-required only on
  // variants that install it (see `StreamingInstance`).
  //
  // `ConstructorParameters<C>` (not `never[]`) keeps each native config
  // constructor — e.g. `new Gemma4Model(config)` / `new QianfanOCRModel(config)`
  // — visible on the generated wrapper for TypeScript consumers. Likewise,
  // `Parameters<C['load']>` keeps each family's native load signature —
  // `[modelPath]` for most, `[modelPath, options?]` for Gemma4 and dense
  // Qwen3.5 external draft models.
  new (...args: ConstructorParameters<C>): StreamingInstance<C, O>;
  load(...args: Parameters<C['load']>): Promise<StreamingInstance<C, O>>;
} {
  const recordPath = opts.recordModelPath;
  const applyTemplate = opts.applyTemplate ?? recordPath;
  const templateContentPolicy = opts.templateContentPolicy;
  const replayAssistantRawText = opts.replayAssistantRawText ?? false;

  // Capture the native callback-based methods before the subclass
  // overrides below shadow them on the prototype.
  const nativeStart = NativeClass.prototype.chatStreamSessionStart;
  const nativeContinue = NativeClass.prototype.chatStreamSessionContinue;
  const nativeContinueTool = NativeClass.prototype.chatStreamSessionContinueTool;
  const nativeChat = NativeClass.prototype as NativeStreamingInstance & NativeChatSessionOperations;

  // `NativeClass` is structurally a constructor; cast to a concrete
  // constructor type so `class extends` accepts it. Runtime behavior is
  // unchanged — we extend the real native class.
  const Base = NativeClass as unknown as new (...args: never[]) => SessionCapableModel;

  class StreamingModelImpl extends Base {
    supportsReplayReasoningCapture(): boolean {
      return true;
    }

    replaysAssistantRawText(): boolean {
      return replayAssistantRawText;
    }

    static async load(modelPath: string, ...rest: unknown[]): Promise<StreamingModel> {
      // Forward any trailing family-specific load options verbatim (e.g.
      // Gemma4/Qwen3.5 `draftModelPath`); families whose
      // native `load` takes only the path receive no extras. The public
      // signature is re-narrowed per family via `Parameters<C['load']>` in
      // the factory return type below.
      const instance = await (NativeClass.load as (...args: unknown[]) => Promise<object>)(modelPath, ...rest);
      // Use `this.prototype` (not `StreamingModelImpl.prototype`) so the
      // concrete subclass declared per family supplies the prototype and
      // `instanceof ConcreteSubclass` holds.
      Object.setPrototypeOf(instance, this.prototype);
      if (recordPath) {
        const resolvedAssetsPath = (instance as { modelAssetsPath?: () => string }).modelAssetsPath?.();
        modelPathsForTokenizers.set(instance, resolvedAssetsPath ?? modelPath);
      }
      return instance as unknown as StreamingModel;
    }

    async chatSessionStart(
      messages: ChatMessage[],
      config?: ChatConfig | null,
      signal?: AbortSignal,
    ): Promise<ChatResult> {
      if (signal == null) {
        if (nativeChat.chatSessionStart == null) {
          throw new Error('Native model does not implement chatSessionStart');
        }
        return await nativeChat.chatSessionStart.call(this, messages, config);
      }
      if (nativeChat.beginChatSessionStart == null) {
        throw new Error('Native model does not implement beginChatSessionStart');
      }
      return await runChatSessionCall(() => nativeChat.beginChatSessionStart!.call(this, messages, config), signal);
    }

    async chatSessionContinue(
      messages: ChatMessage[],
      config?: ChatConfig | null,
      signal?: AbortSignal,
    ): Promise<ChatResult> {
      if (signal == null) {
        if (nativeChat.chatSessionContinue == null) {
          throw new Error('Native model does not implement chatSessionContinue');
        }
        return await nativeChat.chatSessionContinue.call(this, messages, config);
      }
      if (nativeChat.beginChatSessionContinue == null) {
        throw new Error('Native model does not implement beginChatSessionContinue');
      }
      return await runChatSessionCall(() => nativeChat.beginChatSessionContinue!.call(this, messages, config), signal);
    }

    async chatSessionContinueTool(
      messages: ChatMessage[],
      config?: ChatConfig | null,
      signal?: AbortSignal,
    ): Promise<ChatResult> {
      if (signal == null) {
        if (nativeChat.chatSessionContinueTool == null) {
          throw new Error('Native model does not implement chatSessionContinueTool');
        }
        return await nativeChat.chatSessionContinueTool.call(this, messages, config);
      }
      if (nativeChat.beginChatSessionContinueTool == null) {
        throw new Error('Native model does not implement beginChatSessionContinueTool');
      }
      return await runChatSessionCall(
        () => nativeChat.beginChatSessionContinueTool!.call(this, messages, config),
        signal,
      );
    }

    // The native methods are callback-based, but `Base` is typed as a
    // `SessionCapableModel` constructor (whose streaming methods already
    // return `AsyncGenerator<ChatStreamEvent>`), so these overrides are
    // type-compatible and need no `@ts-expect-error` suppression. The
    // callback bridging happens at runtime via the captured natives.
    async *chatStreamSessionStart(
      messages: ChatMessage[],
      config?: ChatConfig | null,
      signal?: AbortSignal,
      control?: ChatStreamControl,
    ): AsyncGenerator<ChatStreamEvent> {
      yield* _runChatStream(
        (callback) => nativeStart.call(this, messages as never, (config ?? null) as never, callback as never),
        signal,
        control,
      );
    }

    async *chatStreamSessionContinue(
      messages: ChatMessage[],
      config?: ChatConfig | null,
      signal?: AbortSignal,
      control?: ChatStreamControl,
    ): AsyncGenerator<ChatStreamEvent> {
      yield* _runChatStream(
        (callback) => nativeContinue.call(this, messages as never, (config ?? null) as never, callback as never),
        signal,
        control,
      );
    }

    async *chatStreamSessionContinueTool(
      messages: ChatMessage[],
      config?: ChatConfig | null,
      signal?: AbortSignal,
      control?: ChatStreamControl,
    ): AsyncGenerator<ChatStreamEvent> {
      yield* _runChatStream(
        (callback) => nativeContinueTool.call(this, messages as never, (config ?? null) as never, callback as never),
        signal,
        control,
      );
    }
  }

  if (applyTemplate) {
    Object.defineProperty(StreamingModelImpl.prototype, 'applyChatTemplate', {
      configurable: true,
      writable: true,
      value(
        this: object,
        messages: ChatMessage[],
        addGenerationPrompt?: boolean | null,
        tools?: ToolDefinition[] | null,
        enableThinking?: boolean | null,
        reasoningEffort?: string | null,
      ): Promise<Uint32Array> {
        return applyChatTemplateFromModelPath(
          this,
          messages,
          addGenerationPrompt,
          tools,
          enableThinking,
          templateContentPolicy,
          reasoningEffort,
        );
      },
    });
  }

  return StreamingModelImpl as unknown as {
    new (...args: ConstructorParameters<C>): StreamingInstance<C, O>;
    load(...args: Parameters<C['load']>): Promise<StreamingInstance<C, O>>;
  };
}

// Each wrapper's options literal lives on its `MODEL_FAMILY_DATA` row
// (`streamOpts` in `family-data.ts`): the row is the single source of truth
// for the per-family knobs, and its `as const` literal type is what makes
// `ResolvedApplyTemplate` resolve `true`/`false` rather than `boolean`.
// `lfm2_moe` has no wrapper of its own — it shares `Lfm2Model` and therefore
// `lfm2`'s row.

/**
 * Qwen3.5 dense model with AsyncGenerator-based session streaming.
 *
 * The empty `extends` inherits the factory's streaming overrides,
 * `static load`, and `applyChatTemplate`, and supplies the concrete
 * `.name === 'Qwen35Model'` and a working `instanceof`. Records its
 * model path so `applyChatTemplate` can serve a lazily built tokenizer.
 */
export class Qwen35Model extends makeStreamingModel(Qwen35ModelNative, FAMILY_ROWS.qwen3_5.streamOpts) {}

/** Qwen3.5 MoE model — see {@link Qwen35Model} for the wrapper shape. */
export class Qwen35MoeModel extends makeStreamingModel(Qwen35MoeModelNative, FAMILY_ROWS.qwen3_5_moe.streamOpts) {}

/** Qwen3.8-Flash-Next with SSD-streamed experts and PLE embeddings. */
export class Qwen4ExpModel extends makeStreamingModel(Qwen4ExpModelNative, FAMILY_ROWS.qwen4_exp.streamOpts) {}

/** DeepSeek-V4.1 Flash GGUF with SSD-streamed experts (text-only). */
export class DeepseekV41Model extends makeStreamingModel(DeepseekV41ModelNative, FAMILY_ROWS.deepseek_v41.streamOpts) {}

/** Hy4-flash GGUF with SSD-streamed experts and vision support. */
export class HyV4FlashModel extends makeStreamingModel(HyV4FlashModelNative, FAMILY_ROWS.hy_v4_flash.streamOpts) {}

/** Inkling-2-Mini hybrid SWA/Global + ShortConv + Looped MoE model with vision support. */
export class Inkling2Model extends makeStreamingModel(Inkling2ModelNative, FAMILY_ROWS.inkling2.streamOpts) {}

/** Mistral 5 / NemoChonk hybrid GDP + DSA + Latent Shortcut MXFP4 MoE model with Pixtral vision support. */
export class NemoChonkModel extends makeStreamingModel(NemoChonkModelNative, FAMILY_ROWS.nemochonk.streamOpts) {}
/** LFM2 model (text-only) — see {@link Qwen35Model} for the wrapper shape. */
export class Lfm2Model extends makeStreamingModel(Lfm2ModelNative, FAMILY_ROWS.lfm2.streamOpts) {}

/** Nemotron 3.5 Lightning (text-only) — see {@link Qwen35Model} for the wrapper shape. */
export class NemotronHModel extends makeStreamingModel(NemotronHModelNative, FAMILY_ROWS.nemotron_h.streamOpts) {}

/** K2-Horizon model (text-only) — see {@link Qwen35Model} for the wrapper shape. */
export class K2HorizonModel extends makeStreamingModel(K2HorizonModelNative, FAMILY_ROWS.k2_horizon.streamOpts) {
  normalizeReasoningEffort(effort: string | undefined): string | undefined {
    switch (effort) {
      case 'none':
      case 'off':
      case 'minimal':
      case 'low':
        return 'low';
      case 'medium':
        return 'medium';
      case 'high':
      case 'xhigh':
      case 'max':
        return 'high';
      default:
        return undefined;
    }
  }
}

/** Gemma4 model (text-only) — see {@link Qwen35Model} for the wrapper shape. */
export class Gemma4Model extends makeStreamingModel(Gemma4ModelNative, FAMILY_ROWS.gemma4.streamOpts) {}

/** Muse-Glimmer text model with embedded DFlash speculative decoding. */
export class MuseGlimmerModel extends makeStreamingModel(MuseGlimmerModelNative, FAMILY_ROWS.muse_glimmer.streamOpts) {}

const FISH_OMNI_AUDIO_START = '<|audio_start|>';
const FISH_OMNI_AUDIO_PAD = '<|audio_pad|>';
const FISH_OMNI_AUDIO_END = '<|audio_end|>';
const FISH_OMNI_AUDIO_SPAN = `${FISH_OMNI_AUDIO_START}${FISH_OMNI_AUDIO_PAD}${FISH_OMNI_AUDIO_END}`;

const FISH_OMNI_DEFAULT_SAMPLE_RATE = 16_000;
const FISH_OMNI_N_FFT = 400;
const FISH_OMNI_WIN_LENGTH = 400;
const FISH_OMNI_HOP_LENGTH = 160;
const FISH_OMNI_PAD_MULTIPLE = 640;

function matchesAscii4(bytes: Uint8Array, offset: number, tag: string): boolean {
  return (
    bytes[offset] === tag.charCodeAt(0) &&
    bytes[offset + 1] === tag.charCodeAt(1) &&
    bytes[offset + 2] === tag.charCodeAt(2) &&
    bytes[offset + 3] === tag.charCodeAt(3)
  );
}

/**
 * Predict the exact number of audio encoder tokens `FishOmniModel` produces
 * for one WAV clip.
 *
 * Mirrors:
 *   - `crates/mlx-audio/src/wav.rs::decode_wav_mono_f32`
 *   - `crates/mlx-audio/src/dsp.rs::SincResampler::new`
 *   - `crates/mlx-core/src/models/fish_omni/model.rs::audio_tokens_for_pcm_len`
 *     (`n_fft=400, win_length=400, hop_length=160, pad_multiple=640`)
 *
 * Returns `1` (the single `<|audio_pad|>` placeholder count) for malformed or
 * unparseable WAV headers so WAV validation / native decode rejects them cleanly.
 */
export function estimateFishOmniAudioClipTokens(
  wavBytes: Uint8Array,
  targetSampleRate: number = FISH_OMNI_DEFAULT_SAMPLE_RATE,
): number {
  const len = wavBytes.byteLength;
  if (
    len < 12 ||
    !matchesAscii4(wavBytes, 0, 'RIFF') ||
    !matchesAscii4(wavBytes, 8, 'WAVE') ||
    !Number.isSafeInteger(targetSampleRate) ||
    targetSampleRate <= 0
  ) {
    return 1;
  }

  const view = new DataView(wavBytes.buffer, wavBytes.byteOffset, len);
  let fmtStart = -1;
  let dataLen = -1;

  let pos = 12;
  while (pos + 8 <= len) {
    const chunkSize = view.getUint32(pos + 4, true);
    const bodyStart = pos + 8;
    const bodyEnd = bodyStart + chunkSize;
    if (bodyEnd > len) {
      return 1;
    }
    if (matchesAscii4(wavBytes, pos, 'fmt ')) {
      if (chunkSize < 16) {
        return 1;
      }
      fmtStart = bodyStart;
    } else if (matchesAscii4(wavBytes, pos, 'data')) {
      dataLen = chunkSize;
    }
    pos = bodyEnd + (chunkSize & 1);
  }

  if (fmtStart < 0 || dataLen < 0) {
    return 1;
  }

  const channels = view.getUint16(fmtStart + 2, true);
  const sampleRate = view.getUint32(fmtStart + 4, true);
  const blockAlign = view.getUint16(fmtStart + 12, true);
  if (channels === 0 || sampleRate === 0 || blockAlign === 0) {
    return 1;
  }

  const frameCount = Math.floor(dataLen / blockAlign);
  const pcm16kLen =
    sampleRate === targetSampleRate
      ? frameCount
      : Number((BigInt(frameCount) * BigInt(targetSampleRate)) / BigInt(sampleRate));

  let padded: number;
  if (pcm16kLen === 0) {
    padded = Math.max(FISH_OMNI_N_FFT, FISH_OMNI_PAD_MULTIPLE);
  } else {
    const rem = pcm16kLen % FISH_OMNI_PAD_MULTIPLE;
    const aligned = rem === 0 ? pcm16kLen : pcm16kLen + (FISH_OMNI_PAD_MULTIPLE - rem);
    padded = Math.max(FISH_OMNI_N_FFT, aligned);
  }

  const frames =
    padded < FISH_OMNI_WIN_LENGTH ? 0 : Math.floor((padded - FISH_OMNI_WIN_LENGTH) / FISH_OMNI_HOP_LENGTH) + 1;
  const fullBlocks = Math.floor(frames / 100) * 13;
  const leave = frames % 100;
  if (leave === 0) {
    return Math.max(1, fullBlocks);
  }
  const l1 = Math.floor((leave - 1) / 2) + 1;
  const l2 = Math.floor((l1 - 1) / 2) + 1;
  const l3 = Math.floor((l2 - 1) / 2) + 1;
  return Math.max(1, fullBlocks + l3);
}

function countLiteralOccurrences(haystack: string, needle: string): number {
  let count = 0;
  let idx = 0;
  while ((idx = haystack.indexOf(needle, idx)) !== -1) {
    count++;
    idx += needle.length;
  }
  return count;
}

/**
 * Prepare chat messages for the unmodified `realtime1-mini-thinker` Jinja chat
 * template. Mirrors `crates/mlx-core/src/models/fish_omni/model.rs::prepare_fish_omni_messages`.
 */
export function prepareFishOmniTemplateMessages(messages: ChatMessage[]): ChatMessage[] {
  const anyAudio = messages.some((m) => (m.audio?.length ?? 0) > 0);
  const out: ChatMessage[] = [];
  for (const msg of messages) {
    if ((msg.images?.length ?? 0) > 0) {
      throw new Error('FishOmniModel: image inputs are not supported (audio + text only)');
    }
    const clipCount = msg.audio?.length ?? 0;
    let content: string;
    if (clipCount > 0) {
      if (msg.role !== 'user') {
        throw new Error(`FishOmniModel: only 'user' messages can contain audio, got role '${msg.role}'`);
      }
      const existingPads = countLiteralOccurrences(msg.content, FISH_OMNI_AUDIO_PAD);
      if (existingPads === clipCount) {
        content = msg.content;
      } else {
        const cleanText = existingPads > 0 ? msg.content.split(FISH_OMNI_AUDIO_PAD).join(' ') : msg.content;
        const spans = FISH_OMNI_AUDIO_SPAN.repeat(clipCount);
        content = cleanText.length > 0 ? `${cleanText}\n${spans}` : spans;
      }
    } else if (anyAudio && msg.content.includes(FISH_OMNI_AUDIO_PAD)) {
      content = msg.content.split(FISH_OMNI_AUDIO_PAD).join(' ');
    } else {
      content = msg.content;
    }

    const cloned: ChatMessage = {
      ...msg,
      content,
    };
    delete cloned.images;
    delete cloned.audio;
    out.push(cloned);
  }
  return out;
}

/** Fish Audio Realtime1-Mini-Thinker (`fish_omni`: causal audio encoder + Qwen3.5-35B-A3B MoE). */
export class FishOmniModel extends makeStreamingModel(FishOmniModelNative, FAMILY_ROWS.fish_omni.streamOpts) {
  override async applyChatTemplate(
    messages: ChatMessage[],
    addGenerationPrompt?: boolean | null,
    tools?: ToolDefinition[] | null,
    enableThinking?: boolean | null,
    reasoningEffort?: string | null,
  ): Promise<Uint32Array> {
    const prepared = prepareFishOmniTemplateMessages(messages);
    return super.applyChatTemplate(prepared, addGenerationPrompt, tools, enableThinking, reasoningEffort);
  }

  expandedPromptTokenCount(promptTokens: Uint32Array, messages: ChatMessage[]): number {
    let targetSampleRate = FISH_OMNI_DEFAULT_SAMPLE_RATE;
    if (typeof this.config === 'function') {
      try {
        const sampleRate = this.config()?.sampleRate;
        if (typeof sampleRate === 'number' && Number.isSafeInteger(sampleRate) && sampleRate > 0) {
          targetSampleRate = sampleRate;
        }
      } catch {
        // Fall back to the fixed 16 kHz Fish Omni frontend rate when invoked on
        // a non-native prototype double (e.g. unit tests without a loaded checkpoint).
      }
    }
    let extraTokens = 0;
    for (const msg of messages) {
      if (!msg.audio || msg.audio.length === 0) continue;
      for (const clip of msg.audio) {
        extraTokens += Math.max(0, estimateFishOmniAudioClipTokens(clip, targetSampleRate) - 1);
      }
    }
    return promptTokens.length + extraTokens;
  }
}

/**
 * Qwen3 (first-gen, text-only) model.
 *
 * Records its model path (so prototype-set + path-recording match the
 * other families) but does not install the factory's path-backed
 * `applyChatTemplate`; it retains the native tokenizer-backed method.
 */
export class Qwen3Model extends makeStreamingModel(Qwen3ModelNative, FAMILY_ROWS.qwen3.streamOpts) {}

/**
 * Qwen3-MoE (sparse Mixture-of-Experts, text-only) model.
 *
 * Records its model path while retaining the native tokenizer-backed
 * `applyChatTemplate` so both SafeTensors directories and bare `.gguf`
 * checkpoints render through the loaded `Qwen3Tokenizer`.
 */
export class Qwen3MoeModel extends makeStreamingModel(Qwen3MoeModelNative, FAMILY_ROWS.qwen3_moe.streamOpts) {}

// -------------------------------------------------------------------
// Compile-time conformance check
// -------------------------------------------------------------------
//
// One mapped-type pass over {@link FAMILY_WRAPPERS}, keyed by `ChatFamilyId`,
// replacing the retired per-family assert blocks. Exhaustiveness comes from
// the key set: a new chat family without a table entry fails the table's
// `satisfies` (and the `FAMILY_WRAPPERS[K]` index in `FamilyCheck`), so the
// registry row type and this table enumerate the complete fan-out. Each
// entry pins the three things the old assert lines pinned:
//
//   - the wrapper instance structurally satisfies `SessionCapableModel`,
//     so `ChatSession<XxxModel>` keeps type-checking downstream
//     (was `_assertSessionCapable`);
//   - it preserves every native member the factory does not replace,
//     `PreservedNativeSurface` (was `_assertPreservedNativeSurfaces`);
//   - `vision` entries keep `supportsImages` + `expandedPromptTokenCount`
//     on BOTH the native class and the wrapper (was
//     `_assertQwenVisionSurfaces`).
//
// Compile-only — the `null as unknown as T` placeholders never run.

interface FamilyWrapperEntry {
  /**
   * The exported per-family class. Its `.name` and `instanceof` are
   * load-bearing (`MTP_AUTO_DEFAULT_SUPPRESSED_MODELS` walks the prototype
   * chain for it, trainers log it), so the table stores the real named
   * class, not a `makeStreamingModel` rebuild.
   */
  readonly wrapper: abstract new (...args: never[]) => unknown;
  /** The native `@mlx-node/core` class the wrapper extends. */
  readonly native: NativeStreamingCtor;
  /** Pins the Qwen media-planner surface on both sides of the wrapper. */
  readonly vision?: true;
}

const FAMILY_WRAPPERS = {
  gemma4: { wrapper: Gemma4Model, native: Gemma4ModelNative },
  muse_glimmer: { wrapper: MuseGlimmerModel, native: MuseGlimmerModelNative },
  qwen3: { wrapper: Qwen3Model, native: Qwen3ModelNative },
  qwen3_moe: { wrapper: Qwen3MoeModel, native: Qwen3MoeModelNative },
  qwen3_5: { wrapper: Qwen35Model, native: Qwen35ModelNative, vision: true },
  qwen3_5_moe: { wrapper: Qwen35MoeModel, native: Qwen35MoeModelNative, vision: true },
  qwen4_exp: { wrapper: Qwen4ExpModel, native: Qwen4ExpModelNative, vision: true },
  deepseek_v41: { wrapper: DeepseekV41Model, native: DeepseekV41ModelNative },
  hy_v4_flash: { wrapper: HyV4FlashModel, native: HyV4FlashModelNative, vision: true },
  inkling2: { wrapper: Inkling2Model, native: Inkling2ModelNative, vision: true },
  nemochonk: { wrapper: NemoChonkModel, native: NemoChonkModelNative },
  lfm2: { wrapper: Lfm2Model, native: Lfm2ModelNative },
  // `lfm2_moe` loads through `lfm2`'s wrapper — there is no `Lfm2MoeModel`
  // class — and `lfm2`'s registry row owns its `streamOpts`.
  lfm2_moe: { wrapper: Lfm2Model, native: Lfm2ModelNative },
  nemotron_h: { wrapper: NemotronHModel, native: NemotronHModelNative },
  k2_horizon: { wrapper: K2HorizonModel, native: K2HorizonModelNative },
  fish_omni: { wrapper: FishOmniModel, native: FishOmniModelNative },
} as const satisfies Record<ChatFamilyId, FamilyWrapperEntry>;

type QwenVisionSurface = Required<Pick<SessionCapableModel, 'supportsImages' | 'expandedPromptTokenCount'>>;

type PreservedNativeSurface<C extends NativeStreamingCtor> = Omit<
  InstanceType<C>,
  NativeStreamingMethod | NativeSessionReplacementMethod
>;

/**
 * `true` for a conforming family; a string literal naming the failure
 * otherwise, so a compile error reads e.g.
 * `Type '"vision surface drift (native): qwen3_5"' is not assignable`.
 */
type FamilyCheck<K extends ChatFamilyId> =
  InstanceType<(typeof FAMILY_WRAPPERS)[K]['wrapper']> extends SessionCapableModel
    ? InstanceType<(typeof FAMILY_WRAPPERS)[K]['wrapper']> extends PreservedNativeSurface<
        (typeof FAMILY_WRAPPERS)[K]['native']
      >
      ? (typeof FAMILY_WRAPPERS)[K] extends { readonly vision: true }
        ? InstanceType<(typeof FAMILY_WRAPPERS)[K]['native']> extends QwenVisionSurface
          ? InstanceType<(typeof FAMILY_WRAPPERS)[K]['wrapper']> extends QwenVisionSurface
            ? true
            : `vision surface drift (wrapped): ${K}`
          : `vision surface drift (native): ${K}`
        : true
      : `preserved-surface drift: ${K}`
    : `not session capable: ${K}`;

type FamilyConformance = { [K in ChatFamilyId]: FamilyCheck<K> };

/**
 * The value half of {@link FamilyConformance}: assigning the resolved record
 * to an all-`true` shape fails to compile on the first drifted key. If a
 * factory override signature drifts away from `SessionCapableModel`, or a
 * native member the factory does not replace disappears, this line errors.
 */
const _familyConformance: { [K in ChatFamilyId]: true } = null as unknown as FamilyConformance;
void _familyConformance;

/**
 * `FamilyStreamOpts` (`family-data.ts`) is the row-side structural mirror of
 * {@link StreamingModelOptions} — the same mirror pattern
 * `FamilyThinkingLevelMap` uses for the agent's thinking-level map. A key-set drift or a widened
 * field type resolves to a failure string, which is not assignable to
 * `true`.
 */
type StreamOptsShapeCheck = keyof FamilyStreamOpts extends keyof StreamingModelOptions
  ? keyof StreamingModelOptions extends keyof FamilyStreamOpts
    ? FamilyStreamOpts extends StreamingModelOptions
      ? StreamingModelOptions extends FamilyStreamOpts
        ? true
        : 'streamOpts drift: StreamingModelOptions widened past FamilyStreamOpts'
      : 'streamOpts drift: FamilyStreamOpts widened past StreamingModelOptions'
    : 'streamOpts drift: StreamingModelOptions has keys FamilyStreamOpts lacks'
  : 'streamOpts drift: FamilyStreamOpts has keys StreamingModelOptions lacks';

const _streamOptsShape: true = null as unknown as StreamOptsShapeCheck;
void _streamOptsShape;
