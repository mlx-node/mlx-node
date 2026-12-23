/**
 * POST /v1/messages — stateless Anthropic Messages API.
 *
 * Every request carries the full conversation in `req.messages`. The
 * Anthropic Messages API is stateless on the wire: there is no
 * `previous_response_id` to thread, and clients (e.g. Claude Code)
 * also do NOT propagate `prompt_cache_key` back to the server. The
 * cross-turn / cross-conversation prefix-reuse path is one of two
 * mutually-exclusive mechanisms, picked at request time based on
 * whether the underlying native model has the block-paged KV cache
 * adapter active (`SessionCapableModel.hasBlockPagedCache?.()`):
 *
 *   * **Paged-active path** (`hasBlockPagedCache()` is true).
 *     Each request allocates a fresh `ChatSession` via
 *     `SessionRegistry.createFreshSession()` and runs a full
 *     `session.reset()` + `primeHistory()` +
 *     `startFromHistory[Stream]()`. The JS-side warm slot is
 *     **not** consulted, **not** leased, and **not** adopted —
 *     cross-request prefix reuse is handled entirely by the native
 *     `BlockAllocator`'s content-addressed prefix-hash table, which
 *     refcounts SYS blocks shared across requests transparently
 *     (two parallel `/v1/messages` requests with the same system
 *     prompt run on distinct `ChatSession` objects but reference
 *     the same physical KV blocks). The non-streaming
 *     `X-Session-Cache` header is promoted from `fresh` to
 *     `prefix_hit` after dispatch when the engine reports
 *     `cachedTokens > 0`.
 *
 *   * **Non-paged path** (the loaded model has no active paged cache).
 *     Each request looks up the warm slot via
 *     `SessionRegistry.getOrCreateWarmAny(requestedSystem, cacheSalt)`. On a
 *     HIT we keep the underlying native KV cache alive
 *     (`resetPreservingNativeCacheForWarmReuse` wipes only JS-side
 *     session state) so the native `verify_cache_prefix_direct` can
 *     recognize the cached prefix and re-prefill only the new
 *     suffix. On a MISS we run a full `session.reset()` to wipe
 *     both JS and native state — a fresh JS session does NOT imply
 *     a fresh native cache (the underlying `SessionCapableModel` is
 *     shared and its native `cached_token_history` persists across
 *     requests). After the dispatch settles we adopt the session
 *     back under the sentinel id `'__msg_warm__'` (or drop on
 *     uncommitted streams / thrown errors) so the next turn can
 *     lease it. The sentinel is never produced by either the OpenAI
 *     or the Anthropic wire format, so cross-endpoint capture via
 *     tier-1 is impossible by construction. The `/v1/responses` and
 *     `/v1/messages` endpoints still SHARE the single warm slot
 *     under the registry's single-warm invariant on this path — a
 *     turn on one side can evict the other's slot.
 *
 * The `prompt_cache_key` request field is still NOT exposed on this
 * endpoint. Cross-conversation block-level cache reuse on the
 * paged path is now driven by native content-addressing instead of
 * the JS warm slot, so adding the field is no longer a prerequisite
 * for that use case.
 */

import type { IncomingMessage, ServerResponse } from 'node:http';

import type { ChatConfig, ChatMessage, ChatResult, ChatStreamProgress, PerformanceMetrics } from '@mlx-node/core';
import {
  isCapacityExhaustedError,
  isContextCapacityError,
  isImageProcessingError,
  retryableErrorCode,
  selectCommittedStreamText,
  validateRequestImagesAsync,
  type ChatSession,
  type ChatStreamControl,
  type ChatStreamEvent,
  type SessionCapableModel,
} from '@mlx-node/lm/chat-session';
import { defaultThinkingBudgetForEffort, type ChatFamilyId } from '@mlx-node/lm/family-data';
import { ToolCallTagBuffer } from '@mlx-node/lm/tool-call-buffer';

import { resetPreservingNativeCacheForWarmReuse } from '../chat-session-warm-reuse.js';
import {
  sendAnthropicBadRequest,
  sendAnthropicError,
  sendAnthropicInternalError,
  sendAnthropicNotFound,
  sendAnthropicOverloaded,
  sendAnthropicRateLimit,
} from '../errors.js';
import { canonicalizeDefaultEffortForFingerprint, type CheckpointEffortOption } from '../host/thinking-levels.js';
import type { IdleSweeper } from '../idle-sweeper.js';
import {
  acquireChatModelUse,
  residentSessionRegistry,
  withAdmissionControlledInference,
} from '../inference-admission.js';
import { canonicalizeSystemForCacheKey, mapAnthropicRequest } from '../mappers/anthropic-request.js';
import {
  anthropicRequestAllowsToolUse,
  buildAnthropicResponse,
  buildContentBlockDelta,
  buildContentBlockStart,
  buildContentBlockStop,
  buildMessageDelta,
  buildMessageStartEvent,
  buildMessageStop,
  buildProgressPing,
  internalToolCallIdToAnthropic,
  mapStopReason,
  visibleAnswerText,
} from '../mappers/anthropic-response.js';
import { withoutReasoningClose } from '../mappers/reasoning-close.js';
import { genId } from '../mappers/response.js';
import { withNestedArguments } from '../mappers/tool-arguments.js';
import type { TurnBudgetFrom } from '../metrics-trace.js';
import {
  type ModelLoadAdmission,
  ModelLoadCancelledError,
  ModelLoadQueueFullError,
  type ModelUse,
  type ModelWorkCoordinator,
} from '../model-work-coordinator.js';
import type { ModelRegistry } from '../registry.js';
import { MAX_OUTPUT_TOKENS, validateAndCanonicalizeHistoryToolOrder } from '../request-validation.js';
import { QueueFullError, type PreDispatchAdmission, type SessionRegistry } from '../session-registry.js';
import { StopSequenceBuffer } from '../stop-sequence-buffer.js';
import {
  awaitDrainOrClose,
  beginSSE,
  endSSE,
  resolveSSEProgressIntervalMs,
  type SSEClientAbortTracker,
  trackSSEClientAbort,
  writeSSEEvent as writeRawSSEEvent,
} from '../streaming.js';
import { sanitizeJsonString, stringifyStrictJson } from '../strict-json.js';
import { longestSuffixPrefixOverlap } from '../text-recovery.js';
import { resolveServerTuningForUsage, type MeasuredPrefill, type ServerTimingForUsage } from '../timing.js';
import {
  createVisibility,
  endJson,
  flushTerminalSSE,
  markSSEMode,
  type TransportVisibility,
  writeFallbackErrorSSE,
} from '../transport-visibility.js';
import { QUARANTINE_MESSAGE, requestFingerprint, type TurnJournal } from '../turn-journal.js';
import { measuredPrefillOf, stampClient, type TracedChatConfig } from '../turn-trace.js';
import type { AnthropicMessagesRequest } from '../types-anthropic.js';

/**
 * Sentinel response id used to adopt and drop the per-model warm slot
 * for `/v1/messages` reuse. The Anthropic Messages API does not
 * produce a `previous_response_id` clients could echo back, and the
 * OpenAI `/v1/responses` side mints fresh `resp_*` ids — so this
 * literal can never collide with a tier-1 lookup from either
 * endpoint. Centralised here to keep the four call sites
 * (`adopt` on success, `drop` on failure, both for streaming and
 * non-streaming) in lockstep.
 */
const MESSAGES_WARM_SLOT_ID = '__msg_warm__';
const CLAUDE_CODE_TITLE_MAX_TOKENS = 128;

function hasSuppressedToolCalls(result: Pick<ChatResult, 'toolCalls'>, body: AnthropicMessagesRequest): boolean {
  return !anthropicRequestAllowsToolUse(body) && result.toolCalls.some((t) => t.status === 'ok');
}

function applyOutputTokenLimit(config: ChatConfig, limit: number | undefined): ChatConfig {
  if (
    limit == null ||
    !Number.isFinite(limit) ||
    limit <= 0 ||
    config.maxNewTokens == null ||
    config.maxNewTokens <= limit
  ) {
    return config;
  }
  return { ...config, maxNewTokens: Math.floor(limit) };
}

function systemText(system: AnthropicMessagesRequest['system']): string {
  if (system == null) return '';
  if (typeof system === 'string') return system;
  return system
    .filter((block): block is Extract<(typeof system)[number], { type: 'text' }> => block.type === 'text')
    .map((block) => block.text)
    .join('\n');
}

function hasTitleJsonSchema(schema: unknown): boolean {
  if (schema == null || typeof schema !== 'object') return false;
  const obj = schema as {
    type?: unknown;
    properties?: unknown;
    required?: unknown;
  };
  if (obj.type !== 'object') return false;
  if (obj.properties == null || typeof obj.properties !== 'object') return false;
  const properties = obj.properties as Record<string, unknown>;
  const title = properties['title'];
  if (title == null || typeof title !== 'object') return false;
  if ((title as { type?: unknown }).type !== 'string') return false;
  return Array.isArray(obj.required) && obj.required.includes('title');
}

function isClaudeCodeTitleGenerationRequest(body: AnthropicMessagesRequest): boolean {
  if (Array.isArray(body.tools) && body.tools.length > 0) return false;
  const format = body.output_config?.format;
  if (format?.type !== 'json_schema' || !hasTitleJsonSchema(format.schema)) return false;

  const prompt = systemText(body.system).toLowerCase();
  return (
    prompt.includes('generate a concise') &&
    prompt.includes('title') &&
    prompt.includes('return json') &&
    prompt.includes('"title"')
  );
}

function applyClaudeCodeTitleFastPath(config: ChatConfig, body: AnthropicMessagesRequest): ChatConfig {
  if (!isClaudeCodeTitleGenerationRequest(body)) return config;
  const cappedMax =
    config.maxNewTokens == null
      ? CLAUDE_CODE_TITLE_MAX_TOKENS
      : Math.min(config.maxNewTokens, CLAUDE_CODE_TITLE_MAX_TOKENS);
  return {
    ...config,
    maxNewTokens: cappedMax,
    reasoningEffort: 'none',
    thinkingTokenBudget: 0,
    includeReasoning: false,
  };
}

/**
 * The server's thinking options: `ServerConfig.thinkingTokenBudget`, `thinkingCycleGuard`, `thinkingEndText`, and
 * with `thinkingLevels` the family whose levels a model name's `extra_body.reasoning_effort` maps through.
 */
export interface ServerThinking {
  tokenBudget?: number;
  cycleGuard?: boolean;
  endText?: string;
  levelsFamily?: (model: string) => string | undefined;
  levelsCheckpointEfforts?: (model: string) => readonly CheckpointEffortOption[] | undefined;
}

/**
 * The server's thinking options on a Messages request (Splash
 * `Frontend._generation_options`): the budget only when the request sets
 * none, the guard and the end text also beside a request's own budget, none
 * of the three for reasoning effort `none`. `from` names where the budget
 * came from.
 */
export function applyServerThinking(
  config: ChatConfig,
  server: ServerThinking | undefined,
  modelFamily?: ChatFamilyId,
  modelDefaultBudget?: number,
  nativeReasoningEffort?: boolean,
): { config: ChatConfig; from: TurnBudgetFrom | undefined } {
  const own = config.thinkingTokenBudget !== undefined;
  if (server === undefined || config.reasoningEffort === 'none') {
    return { config, from: own ? 'request' : undefined };
  }
  const effortBudget = own
    ? undefined
    : defaultThinkingBudgetForEffort(modelFamily, config.reasoningEffort, { nativeReasoningEffort });
  const serverBudget = server.tokenBudget;
  // Apply the host cap as an upper bound over any operator-configured per-model
  // budget first, then over any family effort default (`AlwaysOnBudgetFromEffort`).
  // When `server.tokenBudget` is unset, leave `thinkingTokenBudget` absent from
  // the request overlay so `samplingDefaults` or native policy resolves it directly.
  const baseBudget = modelDefaultBudget ?? effortBudget;
  const resolvedBudget = own
    ? config.thinkingTokenBudget
    : serverBudget === undefined
      ? undefined
      : baseBudget !== undefined
        ? Math.min(baseBudget, serverBudget)
        : serverBudget;
  const budget = !own && resolvedBudget !== undefined;
  const zeroBudget = resolvedBudget === 0;
  const guard = !zeroBudget && server.cycleGuard === true;
  const endText = !zeroBudget && server.endText !== undefined && server.endText !== '' ? server.endText : undefined;
  if (!budget && !guard && endText === undefined) return { config, from: own ? 'request' : undefined };
  const out: ChatConfig = { ...config };
  if (budget) out.thinkingTokenBudget = resolvedBudget;
  if (guard) out.thinkingCycleGuard = true;
  if (endText !== undefined) out.thinkingEndText = endText;
  const from: TurnBudgetFrom | undefined = own
    ? 'request'
    : !budget
      ? undefined
      : baseBudget !== undefined && serverBudget !== undefined && baseBudget <= serverBudget
        ? modelDefaultBudget !== undefined
          ? undefined
          : 'request'
        : 'server';
  return { config: out, from };
}

// Non-streaming path

async function handleNonStreaming(
  res: ServerResponse,
  result: ChatResult,
  body: AnthropicMessagesRequest,
  visibility: TransportVisibility,
  stopSequences: string[],
  outputClampedToContext: boolean,
  serverTiming?: ServerTimingForUsage,
  deltaStop: DeltaStop | null = null,
): Promise<void> {
  const messageId = genId('msg_');

  // Honor client-supplied `stop_sequences`: scan the SAME visible text the
  // response builder will emit for the earliest configured stop string. When
  // the request disallows tools but the parser still produced a tool call and
  // `result.text` is empty, `buildAnthropicContent` emits the recovered
  // suppressed-tool text — so the scan must mirror that recovery gate and run
  // over the recovered text, not the empty `result.text`. The scan does
  // push+flush so a complete stop that `push()` held back (a longer
  // overlapping stop was still viable) is resolved at end-of-text, matching
  // the streaming done-path. On a match we truncate the text the response is
  // built from at the match (dropping the stop string and everything after it)
  // and report `stop_reason: 'stop_sequence'` + `stop_sequence: '<matched>'`;
  // `buildAnthropicResponse` then suppresses tool calls and the recovery
  // branch and emits the truncated text verbatim. The native `ChatResult` is
  // left untouched. With no match `responseResult` stays `result` (full text
  // retained — `flush()` releases any held incomplete partial as normal text),
  // so behavior is byte-identical to a request without `stop_sequences`.
  const visibleText = visibleAnswerText(result, anthropicRequestAllowsToolUse(body));

  let matchedStopSequence: string | null = null;
  let responseResult = result;
  if (deltaStop !== null) {
    // The scan that stopped decode decides text and sequence (Splash: one
    // `CallbackStreamer` per request).
    matchedStopSequence = deltaStop.matched;
    responseResult = { ...result, text: deltaStop.cut };
  } else if (stopSequences.length > 0) {
    const stopBuffer = new StopSequenceBuffer(stopSequences);
    const pushed = stopBuffer.push(visibleText);
    const flushed = stopBuffer.flush();
    const matched = pushed.matched ?? flushed.matched;
    if (matched !== null) {
      matchedStopSequence = matched;
      responseResult = { ...result, text: pushed.safeText + flushed.safeText };
    }
  }

  // `result.performance` is only populated when `reportPerformance: true`
  // rides on the underlying `ChatConfig`; otherwise the field is
  // `undefined` and the mapper elides the wire-extension fields. The
  // launcher wires the flag on for verbose-log builds and leaves it off
  // by default, matching how `cachedTokens` is treated through
  // `buildAnthropicResponse`.
  const response = buildAnthropicResponse(
    { ...responseResult, toolCalls: withNestedArguments(responseResult.toolCalls, body.tools) },
    body,
    messageId,
    result.performance,
    anthropicRequestAllowsToolUse(body),
    serverTiming,
    matchedStopSequence,
    outputClampedToContext,
  );

  // The request AbortSignal reaches the normal session method, whose wrapper
  // maps it to native cancellation at the next model safepoint. `endJson` keeps
  // the final pre-entry destroyed check for the transport race after decode.
  await endJson(res, stringifyStrictJson(response), visibility);
}

// Streaming path

/**
 * Handler-side success signal for the streaming path. `ok === true` ONLY when
 * we reached the clean `message_stop` terminal — i.e. `successful` was true at
 * the post-loop gate. Every failure path that emits the streaming `error`
 * terminal (mid-decode throw, client abort, `finishReason=error`, iterator
 * exhaustion, missing-done) returns `ok: false`. The caller pairs this with
 * the producer-side `wasCommitted()` to decide adopt vs. drop on the warm
 * slot — both must be true to adopt. See the gate in `handleCreateMessage`.
 */
interface MessagesStreamingHandlerResult {
  ok: boolean;
  suppressedToolCalls: boolean;
}

async function handleStreamingNative(
  res: ServerResponse,
  chatStream: AsyncGenerator<ChatStreamEvent>,
  body: AnthropicMessagesRequest,
  wasCommitted: () => boolean,
  httpReq: IncomingMessage | undefined,
  visibility: TransportVisibility,
  emitReasoning: boolean,
  stopSequences: string[],
  outputClampedToContext: boolean,
  serverTiming?: ServerTimingForUsage,
  control?: ChatStreamControl,
  stop?: (committedText: string) => boolean,
): Promise<MessagesStreamingHandlerResult> {
  const abort = trackSSEClientAbort(res, httpReq);
  try {
    return await handleStreamingNativeWithAbort(
      res,
      chatStream,
      body,
      wasCommitted,
      abort,
      visibility,
      emitReasoning,
      stopSequences,
      outputClampedToContext,
      serverTiming,
      control,
      stop,
    );
  } finally {
    abort.dispose();
  }
}

async function handleStreamingNativeWithAbort(
  res: ServerResponse,
  chatStream: AsyncGenerator<ChatStreamEvent>,
  body: AnthropicMessagesRequest,
  wasCommitted: () => boolean,
  abort: SSEClientAbortTracker,
  visibility: TransportVisibility,
  emitReasoning: boolean,
  stopSequences: string[],
  outputClampedToContext: boolean,
  serverTiming?: ServerTimingForUsage,
  control?: ChatStreamControl,
  stop?: (committedText: string) => boolean,
): Promise<MessagesStreamingHandlerResult> {
  const streamStartMs = Date.now();
  const messageId = genId('msg_');
  // `runSessionStreaming` completed the exact token/capacity preflight before
  // handing us this iterator. Commit SSE immediately instead of entering the
  // generator here: its first `next()` also starts image processing/prefill and
  // may not resolve until the first generated token.
  beginSSE(res);
  // Commit SSE wire format now so any throw before the terminal event routes
  // to the streaming error epilogue instead of corrupting the JSON path.
  markSSEMode(visibility);

  // A native event can expand into several SSE frames. Preserve the first
  // false write until the loop awaits it, and install the drain/close/error
  // listeners immediately so an intervening iterator fetch cannot miss drain.
  let pendingDrain: Promise<void> | null = null;
  const writeSSEEvent = (response: ServerResponse, eventType: string, data: object): void => {
    const ok = writeRawSSEEvent(response, eventType, data);
    if (!ok && pendingDrain === null) {
      const drain = awaitDrainOrClose(response, { onTimeout: () => abort.markAborted() });
      pendingDrain = drain;
      // Progress ticks read `pendingDrain` while the loop waits on the native
      // stream, so it must clear on drain, not on the next native event.
      void drain.then(() => {
        if (pendingDrain === drain) pendingDrain = null;
      });
    }
  };
  const drainPending = async (): Promise<void> => {
    const drain = pendingDrain;
    if (drain === null) return;
    await drain;
    if (pendingDrain === drain) pendingDrain = null;
  };

  // Single-open-block state machine (Splash `BlockSequencer` parity):
  // `nextBlockIndex` is strictly monotonic and at most one content block is
  // open at a time, supporting arbitrarily interleaved thinking/text blocks
  // (`reasoning_returns` on Inkling2 / Gemma4).
  type OpenBlock = { kind: 'thinking' | 'text'; index: number };
  let nextBlockIndex = 0;
  // Held in a box so TypeScript's control-flow analysis does not narrow
  // `open` to `null` across closure mutations in `ensureOpenBlock`/`closeOpenBlock`.
  const blockState: { open: OpenBlock | null } = { open: null };
  let everEmittedThinking = false;
  let everEmittedText = false;
  const closeOpenBlock = (): void => {
    if (blockState.open === null) return;
    writeSSEEvent(res, 'content_block_stop', buildContentBlockStop(blockState.open.index));
    blockState.open = null;
  };
  const ensureOpenBlock = (kind: 'thinking' | 'text'): number => {
    if (blockState.open?.kind === kind) return blockState.open.index;
    closeOpenBlock();
    const index = nextBlockIndex++;
    if (kind === 'thinking') {
      everEmittedThinking = true;
      writeSSEEvent(
        res,
        'content_block_start',
        buildContentBlockStart(index, {
          type: 'thinking',
          thinking: '',
          // Local models have no encrypted-reasoning service, so the
          // signature is a placeholder — clients that require the field
          // (e.g. strict Anthropic-schema consumers) still deserialize.
          signature: '',
        }),
      );
    } else {
      everEmittedText = true;
      writeSSEEvent(
        res,
        'content_block_start',
        buildContentBlockStart(index, {
          type: 'text',
          text: '',
        }),
      );
    }
    blockState.open = { kind, index };
    return index;
  };
  let emittedTextLength = 0;
  // Whitespace-only text seen before a text block is open is buffered
  // here so we don't open a text content block that the client would have
  // to render as a stray `"\n\n"` immediately before a tool_use block or a
  // returning thinking block. Flushed lazily when the first non-whitespace
  // text delta arrives; dropped silently when a non-text block (tool_use) is
  // about to open or when the stream ends without further text. While a text
  // block is open (`openBlock?.kind === 'text'`), subsequent whitespace-only
  // deltas pass through to keep streamed text byte-accurate.
  let pendingLeadingWhitespace = '';
  // Mirror of the actual streamed text body, used by the malformed-tool-call
  // recovery branches below. `emittedTextLength` counts bytes of streamed text
  // — but `event.text` on the terminal `done` chunk is the post-</think>-trim
  // cleaned text from the native `split_at_think_end`, so streamed and final
  // prefixes can diverge (e.g. streamed=`"\n\n<tool_call>..."`,
  // finalText=`"<tool_call>..."`). The recovery branches use
  // `longestSuffixPrefixOverlap(emittedText, finalText)` to find the unsent
  // suffix instead of a length-based slice that would chop characters.
  let emittedText = '';
  const tagBuffer = new ToolCallTagBuffer();
  // Client-supplied `stop_sequences` detector. Feeds on the visible text that
  // survives `tagBuffer` (structural-marker stripping) so it never sees tool
  // markup. An empty `stopSequences` constructs a pass-through buffer
  // (`push` returns its input verbatim, `flush` returns ''), so the wire is
  // byte-identical to a request without `stop_sequences`. When a stop string
  // matches, `matchedStopSequence` is recorded, all later visible text is
  // suppressed, and the done-path emits nothing past the stop. The done-path
  // also scans the terminal / recovered visible text on this SAME buffer (with
  // any held partial still in place), so a stop straddling the stream/terminal
  // boundary is caught with buffer continuity.
  const stopBuffer = new StopSequenceBuffer(stopSequences);
  let matchedStopSequence: string | null = null;
  let stopSent = false;

  // Terminal emission is deferred until after the loop drains so `wasCommitted()`
  // reads an authoritative `session.turns`. On a committed done chunk we emit
  // `message_delta` + `message_stop`; on an uncommitted terminal (finishReason=error,
  // mid-decode throw, client abort, iterator exhaustion) we emit a single streaming
  // `error` event and withhold `message_stop`.
  let sawDone = false;
  let terminalStopReason: string | null = null;
  let terminalNumTokens = 0;
  let terminalPromptTokens: number | undefined;
  // Captured from the terminal `done` chunk so the success-branch
  // `buildMessageDelta` can emit Anthropic-spec cache accounting
  // (`cache_read_input_tokens` + reduced `input_tokens`) on warm
  // hits. Stays `undefined` on streams whose terminal chunk omits
  // the field — mocks and any future in-process driver that hasn't
  // adopted the surface — so `buildMessageDelta` falls back to the
  // pre-Round-6 behaviour.
  let terminalCachedTokens: number | undefined;
  // Captured from the terminal `done` chunk so the success-branch
  // `buildMessageDelta` can attach the server-extension perf fields
  // (`time_to_first_token_ms`, `prefill_tokens_per_second`,
  // `decode_tokens_per_second`). Stays `undefined` when the underlying
  // dispatch did not opt into performance reporting (or when a mock
  // bridge omits the field) — the mapper elides the fields rather
  // than emitting zeros.
  let terminalPerformance: PerformanceMetrics | undefined;
  let terminalPrefill: MeasuredPrefill | undefined;
  let terminalErrorMessage: string | null = null;
  const allowToolUse = anthropicRequestAllowsToolUse(body);
  let suppressedToolCalls = false;

  // `thrownError` sticks on a generator throw. The outer abort tracker remains
  // armed through post-loop residual writes and the terminal flush as well as
  // the decode loop itself.
  let thrownError: Error | null = null;

  // The outer wrapper's abort listeners precede the first body write so an
  // asynchronous socket error is authoritative before the drain wait resumes.
  writeSSEEvent(res, 'message_start', buildMessageStartEvent(body, messageId, 0));

  // Progress pings go through the local writer so a full socket buffer sets
  // `pendingDrain`; a tick never writes while one is pending.
  let lastProgress: ChatStreamProgress | null = null;
  const progressTimer =
    control === undefined
      ? null
      : setInterval(() => {
          if (abort.aborted || pendingDrain !== null || res.writableEnded || res.destroyed) return;
          let snapshot: ChatStreamProgress | null;
          try {
            snapshot = control.read?.() ?? null;
          } catch {
            // A throw here would be uncaught in the timer callback.
            return;
          }
          if (snapshot === null) return;
          const ping = buildProgressPing(snapshot, lastProgress, Date.now() - streamStartMs);
          if (ping === null) return;
          lastProgress = snapshot;
          writeSSEEvent(res, 'ping', ping);
        }, resolveSSEProgressIntervalMs());
  progressTimer?.unref();

  try {
    for await (const event of chatStream) {
      await drainPending();
      if (abort.aborted) break;
      if (event.done) {
        sawDone = true;

        // An error terminal must NOT flush content blocks — doing so would race
        // with the post-loop close and advertise a clean fan-out that the
        // session rolled back.
        if (event.finishReason === 'error') {
          terminalErrorMessage = 'model reported finishReason=error';
          break;
        }

        // Flush the tag buffer's residual but keep the stop buffer intact: it
        // may still hold a partial from the streamed deltas, and a stop can
        // straddle the boundary between that held partial, the tag residue, and
        // the native terminal/recovered text. All of it runs through the SAME
        // buffer, in stream order, with a single flush, BEFORE the stop match,
        // the emitted text, and the tool decision are finalized.
        const tagResidual = tagBuffer.flush();
        const heldPartial = stopBuffer.pending;

        const parsedToolCalls = withNestedArguments(
          event.toolCalls.filter((t) => t.status === 'ok'),
          body.tools,
        );
        if (!allowToolUse && parsedToolCalls.length > 0) {
          suppressedToolCalls = true;
        }
        const finalText = visibleAnswerText(event, allowToolUse);

        // The visible text the stream already RECEIVED, in stream order: what
        // reached the wire (`emittedText`), the parked leading whitespace the
        // detector already cleared but no block has shown yet
        // (`pendingLeadingWhitespace`), the still-held detector partial
        // (`heldPartial`), and the tag residue about to be scanned
        // (`tagResidual`). Every parked/held byte is counted exactly once so the
        // recovered terminal text is only the suffix of `finalText` the stream
        // has not already accounted for — omitting the parked whitespace would
        // make a full-text `finalText` look entirely unsent and replay the
        // already-received prefix.
        const streamedReceived = emittedText + pendingLeadingWhitespace + heldPartial + tagResidual;
        let recoveredTail = '';
        if (finalText) {
          if (!everEmittedText && heldPartial.length === 0 && tagResidual.length === 0) {
            // Nothing was streamed or held: the whole `finalText` is terminal.
            recoveredTail = finalText;
          } else if (!streamedReceived.includes(finalText)) {
            // `finalText` extends past what the stream produced: recover the
            // suffix beyond the longest overlap. The `includes` guard skips the
            // duplicate-trim case where `finalText` is a substring of the
            // received text (native `.trim()` / post-`</think>` shrinkage).
            recoveredTail = finalText.slice(longestSuffixPrefixOverlap(streamedReceived, finalText));
          }
        }

        // One continuous scan — held partial (already buffered) + tag residue +
        // recovered tail, in stream order, with a single flush at the end. A
        // stop matched anywhere here is caught with buffer continuity, and
        // `matchedStopSequence` is finalized before tool emission and
        // `stop_reason`. With an empty `stopSequences` the buffer is a
        // pass-through, so `terminalVisible` equals the released text verbatim.
        let terminalVisible = '';
        for (const segment of [tagResidual, recoveredTail]) {
          const pushed = stopBuffer.push(segment);
          if (pushed.matched !== null) {
            matchedStopSequence = pushed.matched;
          }
          terminalVisible += pushed.safeText;
        }
        const flushed = stopBuffer.flush();
        if (flushed.matched !== null) {
          matchedStopSequence = flushed.matched;
        }
        terminalVisible += flushed.safeText;

        // Parked leading whitespace belongs in front of RELEASED held content
        // (a stop-buffer partial or tag residue). When the terminal text is
        // purely native `finalText` recovery, `finalText` already carries that
        // whitespace, so prepending it would double those bytes.
        const prependParked = heldPartial.length > 0 || tagResidual.length > 0;

        // Reasoning delivered only on `done` (never streamed via intermediate
        // `isReasoning === true` deltas, e.g. native `MuseGlimmerEmitter`) must
        // still be emitted as a proper Anthropic `thinking` content block when
        // reasoning output is enabled.
        const emitDoneOnlyThinking = (): void => {
          if (!emitReasoning || everEmittedThinking || !event.thinking) return;
          const thinkingIndex = ensureOpenBlock('thinking');
          writeSSEEvent(
            res,
            'content_block_delta',
            buildContentBlockDelta(thinkingIndex, {
              type: 'thinking_delta',
              thinking: event.thinking,
            }),
          );
          closeOpenBlock();
        };

        if (blockState.open?.kind === 'text') {
          // A text block is currently open from the streamed deltas: append the
          // newly released terminal text (if any), then close the block.
          if (terminalVisible) {
            emittedText += terminalVisible;
            emittedTextLength += terminalVisible.length;
            writeSSEEvent(
              res,
              'content_block_delta',
              buildContentBlockDelta(blockState.open.index, {
                type: 'text_delta',
                text: terminalVisible,
              }),
            );
          }
          closeOpenBlock();
          pendingLeadingWhitespace = '';
          // Emit done-only thinking after closing the open text block and before
          // any final `tool_use` blocks so SSE block indices remain monotonic.
          emitDoneOnlyThinking();
        } else {
          // No text block currently open: emit done-only thinking BEFORE any
          // terminal text or `tool_use` block to match canonical Anthropic block
          // order (`thinking` -> `text` -> `tool_use`) and keep the stop-sequence
          // empty-text gate (`!everEmittedThinking`) exact.
          emitDoneOnlyThinking();
          // Build the terminal text body (fronted by parked whitespace only when
          // it precedes released held content), or from the parked whitespace
          // alone when a stop truncated the turn right after it.
          const body = terminalVisible
            ? prependParked
              ? pendingLeadingWhitespace + terminalVisible
              : terminalVisible
            : matchedStopSequence !== null
              ? pendingLeadingWhitespace
              : '';
          pendingLeadingWhitespace = '';
          // Open a text block for non-whitespace content, for a stop-truncated
          // prefix (so the streamed body equals the non-streaming one), or for
          // pure native `finalText` recovery (mirrors emitting recovered text
          // verbatim). A stop that consumed all visible output opens an empty
          // text block only when no thinking block was sent, as the
          // non-streaming content does. Whitespace-only released held content
          // opens no block.
          const openTextBlock =
            (matchedStopSequence !== null && (body.length > 0 || !everEmittedThinking)) ||
            (body.length > 0 && (body.trim().length > 0 || !prependParked));
          if (openTextBlock) {
            // `ensureOpenBlock('text')` closes any open thinking block first.
            const textIndex = ensureOpenBlock('text');
            if (body.length > 0) {
              emittedText += body;
              emittedTextLength += body.length;
              writeSSEEvent(
                res,
                'content_block_delta',
                buildContentBlockDelta(textIndex, {
                  type: 'text_delta',
                  text: body,
                }),
              );
            }
            closeOpenBlock();
          } else {
            // Close any dangling thinking block before tool_use / terminal.
            closeOpenBlock();
          }
        }

        // Decide tool emission only AFTER the full terminal stop scan: when a
        // stop matched ANYWHERE (the pre-tool visible text OR the
        // terminal/recovered text) the tool calls are suppressed so a streamed
        // turn never carries both a tool_use block and
        // `stop_reason: 'stop_sequence'`. This keeps streaming in lockstep with
        // the non-streaming path (`buildAnthropicResponse`).
        const okToolCalls = allowToolUse && matchedStopSequence === null ? parsedToolCalls : [];
        const hasToolCalls = okToolCalls.length > 0;

        for (const tc of okToolCalls) {
          // Translate native `call_<uuid>` ids (minted by the Rust parser,
          // which keeps the OpenAI Responses convention) into the
          // Anthropic-spec `toolu_<uuid>` shape at the wire boundary.
          // The `genId('toolu_')` fallback covers the case where the
          // native side did not populate an id (an in-process driver or
          // a legacy bridge).
          const toolId = tc.id != null ? internalToolCallIdToAnthropic(tc.id) : genId('toolu_');
          // Model-generated arguments are verbatim JSON text: raw control
          // characters inside its string literals make a bare JSON.parse
          // throw (a 500 mid-stream) and would leak unescaped bytes into the
          // partial_json frame. Sanitize first — byte-identical for
          // compliant input — then emit the sanitized document itself so
          // the inner JSON clients parse incrementally stays strict.
          const sanitizedArgs = typeof tc.arguments === 'string' ? sanitizeJsonString(tc.arguments) : undefined;
          // The sanitized string text is usually the partial_json payload
          // verbatim, but `partial_json` must assemble into a JSON OBJECT for
          // Anthropic clients — sanitized text that is structurally malformed
          // (`{"city":`) or valid JSON with a non-object root fails client-side
          // assembly where the non-streaming mapper falls back to `{}`. Parse
          // once to prove objectness; on failure emit the same empty object.
          // Non-string arguments must be non-null, non-array objects too.
          const partialJson = (() => {
            if (sanitizedArgs !== undefined) {
              try {
                const parsed: unknown = JSON.parse(sanitizedArgs);
                if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
                  return sanitizedArgs;
                }
              } catch {
                // fall through to the `{}` fallback
              }
              return '{}';
            }
            if (typeof tc.arguments === 'object' && tc.arguments !== null && !Array.isArray(tc.arguments)) {
              return stringifyStrictJson(tc.arguments);
            }
            return '{}';
          })();

          const toolBlockIndex = nextBlockIndex++;
          writeSSEEvent(
            res,
            'content_block_start',
            buildContentBlockStart(toolBlockIndex, {
              type: 'tool_use',
              id: toolId,
              name: tc.name,
              input: {},
            }),
          );
          writeSSEEvent(
            res,
            'content_block_delta',
            buildContentBlockDelta(toolBlockIndex, {
              type: 'input_json_delta',
              partial_json: partialJson,
            }),
          );
          writeSSEEvent(res, 'content_block_stop', buildContentBlockStop(toolBlockIndex));
        }

        // Capture terminal state and break — actual `message_delta` / `message_stop` /
        // `error` emission is deferred until after the loop so `wasCommitted()` reads
        // an authoritative `session.turns` (the producer's finally runs on break).
        terminalStopReason = mapStopReason(
          event.finishReason,
          hasToolCalls,
          matchedStopSequence,
          outputClampedToContext,
        );
        terminalNumTokens = event.numTokens;
        terminalPromptTokens = event.promptTokens;
        terminalCachedTokens = event.cachedTokens;
        terminalPerformance = event.performance;
        // Read before the `break`: the bridge clears the reader once the loop is left.
        try {
          terminalPrefill = measuredPrefillOf(control?.read?.() ?? null);
        } catch {
          terminalPrefill = undefined;
        }
        break;
      }

      // Delta event
      if (event.isReasoning) {
        if (!emitReasoning) continue;
        const deltaText = withoutReasoningClose(event.text);
        if (!deltaText) continue;

        if (blockState.open?.kind === 'text') {
          // Flush any held partial from `tagBuffer` into the open text block
          // before closing it and starting a fresh thinking block (structural
          // tags cannot span across a reasoning boundary).
          const tagResidual = tagBuffer.flush();
          if (tagResidual) {
            const stopPushed = stopBuffer.push(tagResidual);
            if (stopPushed.matched !== null) {
              matchedStopSequence = stopPushed.matched;
            }
            if (stopPushed.safeText) {
              emittedText += stopPushed.safeText;
              emittedTextLength += stopPushed.safeText.length;
              writeSSEEvent(
                res,
                'content_block_delta',
                buildContentBlockDelta(blockState.open.index, {
                  type: 'text_delta',
                  text: stopPushed.safeText,
                }),
              );
            }
          }
        }
        const thinkingIndex = ensureOpenBlock('thinking');
        writeSSEEvent(
          res,
          'content_block_delta',
          buildContentBlockDelta(thinkingIndex, {
            type: 'thinking_delta',
            thinking: deltaText,
          }),
        );
      } else {
        // Text delta with structural-marker buffering. Even when the
        // request did not advertise tools, model-side tool/channel/turn
        // markers are transport structure, not user-visible text.
        const { safeText, tagFound, cleanPrefix } = tagBuffer.push(event.text);
        if (tagFound) {
          // A structural tag (`<tool_call>` etc.) follows, so the visible
          // text before it terminates here. Only `cleanPrefix` is fresh
          // model text — route it through the stop-sequence detector so a
          // configured stop string landing in it (e.g. "...HALT " right
          // before a `<tool_call>`) is honored, not leaked. Do NOT flush the
          // detector here: a held partial (e.g. "HA" of "HALT") must stay
          // buffered, because the native cleaned done text can reconstitute
          // the bytes that followed the suppressed tag and complete the stop
          // across that boundary. The done-path scans the held partial
          // together with the terminal/recovered text and resolves it —
          // releasing it as visible text if it cannot complete, or suppressing
          // it if it does. `pendingLeadingWhitespace` is whitespace the
          // detector already cleared on an earlier delta (held back only
          // because no text block was open yet), so it is prepended OUTSIDE
          // the buffer: re-pushing it would double-scan it AND, because the
          // buffer queues it after any held partial, invert stream order
          // (e.g. held "H" + buffered " " -> "H ") or forge a false match. On
          // a match `matchedStopSequence` is recorded so the terminal reports
          // `stop_sequence`. With an empty `stopSequences` the detector is a
          // pass-through, so `visibleText === pendingLeadingWhitespace +
          // cleanPrefix` and the wire is byte-identical to today.
          const stopPushed = stopBuffer.push(cleanPrefix);
          if (stopPushed.matched !== null) {
            matchedStopSequence = stopPushed.matched;
          }
          const visibleText = pendingLeadingWhitespace + stopPushed.safeText;
          // Mirror the original `cleanPrefix.trim()` gate, now on the
          // detector's safe text: emit only when there is non-whitespace to
          // show, so a pure-whitespace prefix never ratifies a stray
          // whitespace-only text block before the tool_use frame. When the
          // safe text is whitespace-only (e.g. the detector is still holding a
          // partial), KEEP it parked so the done-path can join it with
          // whatever the held partial releases — clearing it here would drop
          // it before that text block opens.
          if (visibleText.trim().length > 0) {
            const textIndex = ensureOpenBlock('text');
            pendingLeadingWhitespace = '';
            emittedText += visibleText;
            emittedTextLength += visibleText.length;
            writeSSEEvent(
              res,
              'content_block_delta',
              buildContentBlockDelta(textIndex, {
                type: 'text_delta',
                text: visibleText,
              }),
            );
          } else {
            pendingLeadingWhitespace = blockState.open?.kind === 'text' ? '' : visibleText;
          }
        } else if (safeText) {
          // Run the tag-buffer's visible text through the stop-sequence
          // detector. `visibleText` is what survives suppression: the buffer
          // holds back a trailing suffix that could be the start of a stop
          // string (released on a later push or at flush), and once a full
          // stop string matches it returns empty `safeText` for the rest of
          // the stream. On a match the turn is stopped (below); the native
          // `done` chunk still arrives and drives the commit gate.
          const stopResult = stopBuffer.push(safeText);
          if (stopResult.matched !== null) {
            matchedStopSequence = stopResult.matched;
          }
          const visibleText = stopResult.safeText;
          if (visibleText) {
            if (blockState.open?.kind !== 'text') {
              // Hold back leading whitespace-only text so a `\n\n` emitted
              // right before a `<tool_call>` tag or a returning thinking block
              // never gets ratified into a standalone text content block. When
              // any non-whitespace arrives we ratify the block once with
              // `pendingLeadingWhitespace + visibleText`.
              const combined = pendingLeadingWhitespace + visibleText;
              if (combined.trim().length === 0) {
                pendingLeadingWhitespace = combined;
              } else {
                const textIndex = ensureOpenBlock('text');
                pendingLeadingWhitespace = '';
                emittedText += combined;
                emittedTextLength += combined.length;
                writeSSEEvent(
                  res,
                  'content_block_delta',
                  buildContentBlockDelta(textIndex, {
                    type: 'text_delta',
                    text: combined,
                  }),
                );
              }
            } else {
              emittedText += visibleText;
              emittedTextLength += visibleText.length;
              writeSSEEvent(
                res,
                'content_block_delta',
                buildContentBlockDelta(blockState.open.index, {
                  type: 'text_delta',
                  text: visibleText,
                }),
              );
            }
          }
        }
      }
      // Splash `stop_matched` → `RuntimeCall.stop`: end decode at the running
      // step and commit the visible text the response holds.
      if (matchedStopSequence !== null && !stopSent) {
        stopSent = true;
        stop?.(emittedText + pendingLeadingWhitespace);
      }
    }
  } catch (err: unknown) {
    // Capture into a sticky flag so the post-loop block routes through the failure
    // epilogue (single streaming `error` event, no `message_stop`).
    thrownError = err instanceof Error ? err : new Error(String(err));
  } finally {
    if (progressTimer !== null) clearInterval(progressTimer);
    await drainPending();
  }

  // Success requires ALL of: sawDone, wasCommitted, no terminal error, no thrown
  // error, no client abort. `terminalErrorMessage` is set when a stream done event
  // arrives with `finishReason=error` (or other in-band model error paths) — those
  // turns must route to the failure epilogue so we emit a streaming `error` and
  // withhold `message_stop`. Every failure path emits a streaming `error` and
  // withholds `message_stop`.
  const committed = wasCommitted();
  const successful = sawDone && committed && terminalErrorMessage == null && thrownError == null && !abort.aborted;

  if (successful) {
    const stopReason = terminalStopReason ?? 'end_turn';
    writeSSEEvent(
      res,
      'message_delta',
      buildMessageDelta(
        stopReason,
        terminalNumTokens,
        terminalPromptTokens,
        terminalCachedTokens,
        terminalPerformance,
        serverTiming,
        matchedStopSequence,
        terminalPrefill,
      ),
    );
    // HTTP/1.1 chunked-encoding trailer: report the engine's cache-hit
    // count once the SSE stream has settled. The header has to wait
    // for `terminalCachedTokens` because `beginSSE` flushes response
    // headers before the dispatch returns. Trailer-aware clients
    // (curl `--trailer-name`, custom HTTP libraries, the verbose
    // logger's response listener) get the authoritative value;
    // SSE-only clients get the same value via the `usage.cache_read_input_tokens`
    // field on `message_delta`. The `Trailer: X-Cached-Tokens` header
    // was announced before `beginSSE` flushed (see messages.ts call site).
    if (typeof terminalCachedTokens === 'number' && terminalCachedTokens > 0) {
      try {
        res.addTrailers({ 'X-Cached-Tokens': String(terminalCachedTokens) });
      } catch {
        // res.addTrailers throws if headers/trailers were not announced
        // up front — non-fatal; the SSE usage field still carries the value.
      }
    }
    await drainPending();
    // The residual drain may have settled because the transport closed or
    // errored. Never emit/adopt a success terminal from the stale snapshot.
    if (!abort.aborted) {
      await flushTerminalSSE(res, 'message_stop', buildMessageStop(), visibility);
      endSSE(res);
      return { ok: true, suppressedToolCalls };
    }
  }
  // Close any dangling content block so the error frame lands at a clean state,
  // then emit the streaming error. Never emit `message_stop` here — pairing it
  // with an error would tell the client the turn completed cleanly.
  closeOpenBlock();
  await drainPending();
  let message: string;
  if (thrownError != null) {
    message = thrownError.message;
  } else if (abort.aborted) {
    message = 'client disconnected before the stream completed';
  } else if (terminalErrorMessage != null) {
    message = terminalErrorMessage;
  } else if (sawDone) {
    message = 'model refused to commit the turn';
  } else {
    message = 'stream ended without a done event';
  }
  // The streaming `error` event is the Anthropic terminal on the failure path.
  const errorType = retryableErrorCode(message) === null ? 'api_error' : 'overloaded_error';
  await flushTerminalSSE(res, 'error', { type: 'error', error: { type: errorType, message } }, visibility);
  endSSE(res);
  return { ok: false, suppressedToolCalls };
}

// Session routing

/**
 * Non-streaming dispatch outcome. Mirrors the `{ result, committed }`
 * shape from the sibling `/v1/responses` endpoint
 * (`responses.ts:1361-1362`) so the warm-slot adopt site can dual-gate
 * on commit success. `committed` is measured against `initialTurns`
 * captured AFTER `primeHistory` AND requires a non-error
 * `finishReason` — see the comment at the gate inside the helper.
 */
interface MessagesNonStreamingOutcome {
  result: ChatResult;
  /** The stop sequence the decode deltas matched, and the text before it. */
  deltaStop: DeltaStop | null;
  committed: boolean;
  /** The context window, not the request's limit, set the output budget. */
  outputClampedToContext: boolean;
}

/** Splash `output_clamped_to_context`: `requested is not None and max_new < requested`. */
function clampedToContext(requested: ChatConfig, constrained: ChatConfig): boolean {
  return (
    requested.maxNewTokens != null &&
    constrained.maxNewTokens != null &&
    constrained.maxNewTokens < requested.maxNewTokens
  );
}

interface DeltaStop {
  matched: string;
  cut: string;
}

/**
 * Splash streams every request through one `CallbackStreamer`: a request with
 * stop sequences runs the stream so a match ends decode (`stop_matched` →
 * `RuntimeCall.stop`). The visible deltas run through the same
 * `ToolCallTagBuffer` → `StopSequenceBuffer` order as the streaming handler.
 * A stream that ends without a done event (an abort) rejects like the sync
 * path.
 */
async function collectStoppedTurn(
  stream: AsyncGenerator<ChatStreamEvent>,
  stopSequences: string[],
  stop: (committedText: string) => boolean,
): Promise<{ result: ChatResult; deltaStop: DeltaStop | null }> {
  const tagBuffer = new ToolCallTagBuffer();
  const stopBuffer = new StopSequenceBuffer(stopSequences);
  let released = '';
  let accumulatedVisible = '';
  let deltaStop: DeltaStop | null = null;
  for await (const event of stream) {
    if (event.done) {
      const text = selectCommittedStreamText(event.text, accumulatedVisible, event.textAuthoritative);
      const result: ChatResult = {
        text,
        toolCalls: event.toolCalls.slice(),
        thinking: event.thinking ?? undefined,
        thinkingEnabled: event.thinkingEnabled,
        numTokens: event.numTokens,
        promptTokens: event.promptTokens,
        reasoningTokens: event.reasoningTokens,
        finishReason: event.finishReason,
        rawText: event.rawText !== '' ? event.rawText : text,
        publicRawText: event.publicRawText,
        cachedTokens: event.cachedTokens ?? 0,
        performance: event.performance,
      };
      return { result, deltaStop };
    }
    if (event.isReasoning === true) continue;
    accumulatedVisible += event.text;
    if (deltaStop !== null) continue;
    const { safeText, tagFound, cleanPrefix } = tagBuffer.push(event.text);
    const pushed = stopBuffer.push(tagFound ? cleanPrefix : safeText);
    released += pushed.safeText;
    if (pushed.matched !== null) {
      deltaStop = { matched: pushed.matched, cut: released };
      stop(released);
    }
  }
  throw new Error('chat session cancelled');
}

/** Prime a session with the full history and run a single turn. */
async function runSessionNonStreaming(
  session: ChatSession<SessionCapableModel>,
  messages: ChatMessage[],
  config: ChatConfig,
  resetNativeCache: boolean,
  signal?: AbortSignal,
  stopSequences: string[] = [],
): Promise<MessagesNonStreamingOutcome> {
  // Dual-branch reset gated by the caller's native-cache policy:
  //
  //   * Full native reset (`resetNativeCache === true`) — run a full
  //     `session.reset()`. A fresh JS session does NOT imply a fresh
  //     native cache — the underlying `SessionCapableModel` is shared
  //     across `ChatSession` lifetimes via `ModelRegistry`, and its
  //     native `cached_token_history` persists across requests. After
  //     the native refactor moved the unconditional wipe out of
  //     `chat_session_start_sync` into the miss branch of
  //     `verify_cache_prefix_direct`, skipping the wipe here would
  //     silently reuse whatever prefix happened to overlap with the
  //     previous (unrelated) request — the cross-request
  //     cache-affinity side channel documented at length in
  //     `responses.ts` (around the matching `runSessionNonStreaming`
  //     branches). Only registry HITS are authorized for cache reuse.
  //
  //   * Preserve native cache (`resetNativeCache === false`) — run the JS-only
  //     `resetPreservingNativeCacheForWarmReuse` so the registry-leased
  //     native KV cache stays alive for `verify_cache_prefix_direct` or
  //     the paged adapter's content-addressed prefix lookup to recover
  //     the reused prefix on this turn. `primeHistory` requires
  //     `turnCount === 0`, which the helper guarantees by wiping
  //     JS-side state only.
  //
  // The JS state resets before `preflightContextCapacity`, whose
  // `mergeConfig` fills an omitted `tools` from the session (a leased warm
  // session still holds the previous turn's); the native reset waits for
  // the preflight so a context-overflow 400 leaves the native cache alone.
  await resetPreservingNativeCacheForWarmReuse(session);
  const preflightStartedAt = Date.now();
  const constrainedConfig = await session.preflightContextCapacity(messages, config);
  const preflightMs = Math.max(0, Date.now() - preflightStartedAt);
  const turnMeta = (config as TracedChatConfig).turnMeta;
  if (turnMeta !== undefined) turnMeta.preflightMs = preflightMs;
  if (resetNativeCache) {
    await session.reset();
  }
  session.primeHistory(messages);
  const initialTurns = session.turns;
  let result: ChatResult;
  let deltaStop: DeltaStop | null = null;
  if (stopSequences.length === 0) {
    result = await session.startFromHistory(constrainedConfig, { signal });
  } else {
    ({ result, deltaStop } = await collectStoppedTurn(
      session.startFromHistoryStream(constrainedConfig, signal),
      stopSequences,
      (cut) => session.stop(cut),
    ));
  }
  // Mirror the streaming-side dual-gate (`streamResult.ok &&
  // outcome.wasCommitted()`) and the sibling `/v1/responses` adopt
  // gate. `ChatSession.startFromHistory` advances `turnCount`
  // unconditionally on a clean resolve, so `session.turns >
  // initialTurns` alone never trips today — every native error path
  // throws. The `finishReason !== 'error'` clause defends the
  // invariant LOCALLY so a future Rust change that resolves
  // `chat_session_start_sync` with `Ok(finish_reason="error")` cannot
  // silently poison the warm slot.
  const committed = session.turns > initialTurns && result.finishReason !== 'error';
  return { result, deltaStop, committed, outputClampedToContext: clampedToContext(config, constrainedConfig) };
}

/**
 * Streaming dispatch outcome. `wasCommitted()` compares `session.turns` against
 * the baseline captured AFTER `primeHistory`, matching the `/v1/responses`
 * streaming commit gate. Called post-drain by the SSE writer to pick the
 * terminal event (success → `message_stop`, failure → streaming `error`).
 */
interface MessagesStreamingOutcome {
  stream: AsyncGenerator<ChatStreamEvent>;
  wasCommitted: () => boolean;
  /** Filled while the native stream runs; read by the progress ping. */
  control: ChatStreamControl;
  /** Ends the turn at the running step and commits `committedText`. */
  stop: (committedText: string) => boolean;
  /** The context window, not the request's limit, set the output budget. */
  outputClampedToContext: boolean;
}

async function runSessionStreaming(
  session: ChatSession<SessionCapableModel>,
  messages: ChatMessage[],
  config: ChatConfig,
  signal: AbortSignal | undefined,
  resetNativeCache: boolean,
): Promise<MessagesStreamingOutcome> {
  // Same dual-branch reset as `runSessionNonStreaming`: native-reset
  // requests wipe both JS and native state to block the cross-request
  // cache-affinity leak described at length in `responses.ts`; native-
  // preserving requests wipe JS-only so the non-paged warm slot or the
  // paged content-addressed cache can recover a verified native prefix.
  // `initialTurns` MUST be captured AFTER the reset zeroes `turns` so
  // the committed check reads correctly.
  //
  // JS state resets before the preflight and native state after it, as in
  // `runSessionNonStreaming`. The preflight runs before any SSE byte, so a
  // context overflow is a clean HTTP 400 that leaves the native cache alone.
  await resetPreservingNativeCacheForWarmReuse(session);
  const preflightStartedAt = Date.now();
  const constrainedConfig = await session.preflightContextCapacity(messages, config);
  const preflightMs = Math.max(0, Date.now() - preflightStartedAt);
  const turnMeta = (config as TracedChatConfig).turnMeta;
  if (turnMeta !== undefined) turnMeta.preflightMs = preflightMs;
  if (resetNativeCache) {
    await session.reset();
  }
  session.primeHistory(messages);
  const initialTurns = session.turns;
  const control: ChatStreamControl = { read: null, stop: null };
  return {
    stream: session.startFromHistoryStream(constrainedConfig, signal, control),
    wasCommitted: () => session.turns > initialTurns,
    control,
    stop: (committedText) => session.stop(committedText),
    outputClampedToContext: clampedToContext(config, constrainedConfig),
  };
}

// Public handler

export async function handleCreateMessage(
  res: ServerResponse,
  body: AnthropicMessagesRequest,
  registry: ModelRegistry,
  httpReq?: IncomingMessage,
  idleSweeper?: IdleSweeper | null,
  resolveModel?: (name: string) => Promise<void>,
  modelWorkCoordinator?: ModelWorkCoordinator,
  serverThinking?: ServerThinking,
  turnJournal?: TurnJournal,
  bindLoadedModel?: (name: string) => boolean,
): Promise<void> {
  if (modelWorkCoordinator) {
    registry.setModelLoadAdmissionCoordinator(modelWorkCoordinator);
  }
  const handlerStartedAt = Date.now();
  let serverModelResolveMs: number | undefined;
  // Split observability for the resolve path: a request that arrives
  // milliseconds after a peer's cold-load should not be billed the full
  // load latency as if it drove the load itself. `serverLoadWaitMs`
  // captures wall-clock spent blocked on the writer lock (whether
  // waiting on a peer or self-loading); `serverLoadOwner` is true only
  // when this request acquired the lock without contention.
  let serverLoadWaitMs: number | undefined;
  let serverLoadOwner: boolean | undefined;

  if (body == null || typeof body !== 'object') {
    sendAnthropicBadRequest(res, 'Request body must be a JSON object');
    return;
  }
  if (!body.model) {
    sendAnthropicBadRequest(res, 'Missing required field: model');
    return;
  }
  if (!body.messages || !Array.isArray(body.messages) || body.messages.length === 0) {
    sendAnthropicBadRequest(res, 'Missing required field: messages');
    return;
  }
  if (body.max_tokens == null || !Number.isInteger(body.max_tokens) || body.max_tokens <= 0) {
    sendAnthropicBadRequest(res, 'Missing required field: max_tokens');
    return;
  }
  if (body.max_tokens > MAX_OUTPUT_TOKENS) {
    // The field is present and a positive integer but too large: the native
    // `ChatConfig.max_new_tokens` is `i32`, and NAPI truncates a JS integer
    // above `i32::MAX` to a NEGATIVE value (then clamped to 0 → a silent empty
    // completion), so an over-large budget must 400 with a clear message
    // rather than be reported as "missing" or silently no-op.
    sendAnthropicBadRequest(res, `Field "max_tokens" must be an integer between 1 and ${MAX_OUTPUT_TOKENS}`);
    return;
  }

  for (const msg of body.messages) {
    if (msg == null || typeof msg !== 'object') {
      sendAnthropicBadRequest(res, 'Each message must be a non-null object');
      return;
    }
  }

  // Run the Anthropic→internal mapping BEFORE the lazy-load hook.
  //
  // Background: in `mlx launch claude` mode `resolveModel` may load a
  // 27GB model from disk (~30s) on first sight of an unknown name. If
  // we then fail mapping (unsupported role, malformed tool block, etc.)
  // we've burned a load — and possibly evicted the currently-resident
  // model — just to return 400 a moment later. Mapping is a pure
  // transform with no side effects, so it's safe to hoist above
  // resolveModel and use as a cheap pre-flight gate.
  let mappedMessages: ChatMessage[];
  let mappedConfig: ChatConfig;
  // Client-supplied `stop_sequences`, validated by the mapper. Threaded into
  // the streaming + non-streaming handlers, which own the detection/truncation.
  let mappedStopSequences: string[];
  const preflightLevelsFamily = serverThinking?.levelsFamily?.(body.model);
  const preflightCheckpointEfforts =
    preflightLevelsFamily === undefined
      ? undefined
      : (serverThinking?.levelsCheckpointEfforts?.(body.model) ?? registry.reasoningEfforts(body.model));
  try {
    ({
      messages: mappedMessages,
      config: mappedConfig,
      stopSequences: mappedStopSequences,
    } = mapAnthropicRequest(body, preflightLevelsFamily, preflightCheckpointEfforts));
  } catch (err) {
    sendAnthropicBadRequest(res, err instanceof Error ? err.message : 'Invalid request');
    return;
  }
  const baseMappedConfig = applyClaudeCodeTitleFastPath(mappedConfig, body);
  // Pre-load quarantine fingerprint stays independent of whether the target
  // model is already loaded (retries after a crash must match before load):
  // `mapAnthropicRequest` only maps advertised `THINKING_LEVELS` wire levels
  // (keeping non-level native efforts such as `xhigh` intact through
  // `applyAnthropicThinking` and `applyServerThinking`, e.g. with
  // `thinking.type: 'disabled'`), and we canonicalize a checkpoint's native
  // default effort (`xhigh` on Muse-Glimmer 1.5) ONLY on the fingerprint copy
  // afterwards while keeping client-supplied budgets distinct from
  // host-injected defaults so `low` (no explicit budget → 256 on LFM2 /
  // Muse 1.0) and explicit `budget_tokens: 12000` do not collide in quarantine.
  const preflightThinking = applyServerThinking(baseMappedConfig, serverThinking);
  mappedConfig = preflightThinking.config;
  const fingerprintConfig = canonicalizeDefaultEffortForFingerprint(
    mappedConfig,
    preflightLevelsFamily,
    preflightCheckpointEfforts,
  );
  const turnFingerprint =
    turnJournal === undefined
      ? null
      : requestFingerprint(
          body.model,
          mappedMessages,
          preflightThinking.from !== undefined
            ? ({ ...fingerprintConfig, thinkingBudgetFrom: preflightThinking.from } as ChatConfig)
            : fingerprintConfig,
        );
  // Splash `_admit`: refused before admission and before any model load or swap.
  if (turnFingerprint !== null && turnJournal?.refuses(turnFingerprint) === true) {
    sendAnthropicError(res, 400, 'invalid_request_error', QUARANTINE_MESSAGE);
    return;
  }

  // Pre-dispatch admission gate (H3, host mode). Mirror of the
  // `/v1/responses` gate — see the long-form rationale there. In host
  // mode resident arrivals bypass the `ModelWorkCoordinator` writer bracket
  // below and proceed toward the continuous-batching lane, but can still park
  // in pre-lock work. Admit-or-429 (Anthropic envelope) against the same
  // per-model budget so that work stays bounded too. Non-resident (cold-load)
  // requests use the coordinator's bounded pre-resolution permit below
  // because no `SessionRegistry` exists yet. The permit is RETAINED through every pre-lock
  // await and handed to `withExclusive` at placement, which consumes it
  // atomically as this request's admission (one budget, one token,
  // never double-counted); it is released only on bail-out exits —
  // explicitly on the early returns before the outer `try`, and by the
  // outer `finally` for everything inside it (idempotent + no-op after
  // handoff).
  let preDispatchAdmission: PreDispatchAdmission | undefined;
  let modelLoadAdmission: ModelLoadAdmission | undefined;
  const preDispatchRegistry = residentSessionRegistry(registry, body.model, bindLoadedModel, modelWorkCoordinator);
  if (preDispatchRegistry) {
    try {
      // Behind the coordinator the request can wait while its model is swapped out: its unit must follow the name.
      if (modelWorkCoordinator) {
        modelLoadAdmission = modelWorkCoordinator.beginRequestLoadAdmission(body.model, preDispatchRegistry);
      } else {
        preDispatchAdmission = preDispatchRegistry.beginPreDispatchAdmission();
      }
    } catch (err) {
      if (err instanceof QueueFullError) {
        sendAnthropicRateLimit(res, `${err.message}. Retry after 1s.`);
        return;
      }
      throw err;
    }
  } else if (resolveModel && modelWorkCoordinator) {
    try {
      modelLoadAdmission = modelWorkCoordinator.beginRequestLoadAdmission(body.model);
    } catch (err) {
      if (err instanceof ModelLoadQueueFullError) {
        sendAnthropicRateLimit(
          res,
          `Model queue full: admission footprint ${err.admissionFootprint} (limit ${err.limit}). Retry after 1s.`,
        );
        return;
      }
      throw err;
    }
  }

  // AbortController wired to disconnect events. Declared at function scope
  // so the outer `finally` can detach listeners on early returns (including
  // disconnects while parked behind another model load); the
  // `abortListenersAttached` flag gates the detach so pre-validation exits
  // skip it safely.
  const abortController = new AbortController();
  const abortReq = httpReq ?? (res as { req?: IncomingMessage }).req;
  const abortSocket = res.socket ?? abortReq?.socket ?? null;
  const onAbortClose = (): void => {
    abortController.abort();
  };
  const onAbortReqClose = (): void => {
    if (abortReq?.complete !== true) {
      abortController.abort();
    }
  };
  const onAbortError = (_err: unknown): void => {
    abortController.abort();
  };
  const isTransportDisconnected = (): boolean =>
    abortController.signal.aborted ||
    res.destroyed ||
    res.writableEnded ||
    abortSocket?.destroyed === true ||
    abortReq?.aborted === true;
  let abortListenersAttached = false;
  const armAbortListeners = (): void => {
    if (abortListenersAttached) return;
    res.once('close', onAbortClose);
    res.once('error', onAbortError);
    if (abortSocket != null) {
      abortSocket.once('close', onAbortClose);
    }
    if (abortReq) {
      abortReq.once('aborted', onAbortClose);
      abortReq.once('close', onAbortReqClose);
      abortReq.once('error', onAbortError);
    }
    // Catch-up abort: a response torn down BEFORE the attach above has
    // already emitted its terminal event, so the `once('close')`
    // listeners will never fire. Consult the response-side socket state
    // directly (a fully consumed IncomingMessage auto-destroys after 'end'
    // on every normal request, so `abortReq.destroyed` is not a disconnect
    // signal — only `abortReq.aborted` is). Makes `streamSignal.aborted`
    // authoritative for pre-load and pre-dispatch disconnect checks.
    if (isTransportDisconnected()) {
      abortController.abort();
    }
    abortListenersAttached = true;
  };
  // Held from here to the end of the request, so the model cannot be swapped
  // out between its load and its last token. Released after the lease.
  let modelUse: ModelUse | undefined;
  let acquiredLeaseModel: SessionCapableModel | undefined;
  let leaseReleased = false;
  // Idle-sweeper bracket flags — hoisted so the outer `finally` can
  // observe whether the `beginRequest()` bump ever happened. Early
  // validation-failure returns skip the bump and therefore also skip
  // the matching `endRequest()`. `idleRequestEnded` is the `done`
  // flag that guarantees the decrement fires exactly once regardless
  // of which finalize path — outer `finally`, `finish`, `close`,
  // `error` — wins the race.
  //
  // Listeners are attached EAGERLY at `beginRequest()` time, not
  // lazily from the outer `finally`. The round-4 review surfaced a
  // leak where a terminal socket event fired before the outer
  // `finally` ran: the lazy attach saw `writableEnded === false` at
  // check time, attached listeners on a socket whose terminal event
  // had already been emitted, and `endRequest()` then never fired,
  // leaving `inFlight` pinned above zero and the sweeper permanently
  // armed.
  let idleRequestStarted = false;
  let idleRequestEnded = false;
  let idleListenersAttached = false;
  const finalizeIdleRequest = (): void => {
    if (!idleRequestStarted) return;
    if (idleRequestEnded) return;
    idleRequestEnded = true;
    idleSweeper?.endRequest();
  };
  const onFinalizeEvent = (): void => {
    finalizeIdleRequest();
  };

  try {
    // Lazy-load hook for a requested name with no resident registry: give the
    // host a chance to register it before we look it up. Behind a coordinator a
    // resident request takes its slot here too: at once while nobody waits, so
    // it reaches the continuous-batching lane, else in the queue of the loads.
    //
    // The load is bracketed by `idleSweeper.withSuspendedDrains` so the
    // post-request drain timer armed by the PREVIOUS request's
    // `endRequest()` cannot fire mid-load. In `mlx launch claude` mode
    // `resolveModel` may invoke a 30s `loadModel()` on first sight of an
    // unknown name; if the prior request's matching `endRequest()`
    // armed the default 30s drain immediately before this load began,
    // the timer would otherwise call `clearCache()` while weight
    // materialization was still allocating through the Metal free pool —
    // exactly the hot-load race `withSuspendedDrains` exists to prevent.
    // The wrapper handles try/finally itself and is a pass-through on
    // the disabled sweeper, so the bracket is unconditional whenever
    // a sweeper is supplied.
    if ((resolveModel && !preDispatchRegistry) || (modelWorkCoordinator && preDispatchRegistry)) {
      armAbortListeners();
      if (isTransportDisconnected()) {
        abortController.abort();
        return;
      }
      // A throw here (bad model path, corrupt weights, native loader failure)
      // would otherwise bubble up to the outer `createHandler` catch which
      // emits the OpenAI-shape `{ error: ... }` envelope via `sendInternalError`.
      // This endpoint is Anthropic; clients parse the
      // `{ type: 'error', error: { type, message } }` shape, so we must
      // serialize the failure through `sendAnthropicInternalError` here. Mirrors
      // the `mapAnthropicRequest` try/catch above.
      try {
        const resolveStartedAt = Date.now();
        const runResolve =
          resolveModel &&
          (() => {
            if (isTransportDisconnected()) {
              abortController.abort();
              throw new ModelLoadCancelledError();
            }
            return idleSweeper
              ? idleSweeper.withSuspendedDrains(() => resolveModel(body.model))
              : resolveModel(body.model);
          });
        if (modelWorkCoordinator) {
          modelUse = await acquireChatModelUse(
            registry,
            body.model,
            bindLoadedModel,
            modelWorkCoordinator,
            runResolve,
            undefined,
            abortController.signal,
          );
          // The coordinator partitions the call into a wait phase and an
          // own-load phase, so `waitMs + ownMs` covers the total elapsed time
          // without overlap. We plumb them straight through into the matching
          // observability fields:
          //  - owner driving a cold load → waitMs ≈ 0, ownMs ≈ load duration
          //  - follower parked behind peer → waitMs ≈ peer load, ownMs = 0
          // A request that waited for nothing omits all three load-timing
          // fields. This matches the documented contract in `timing.ts` where
          // `server_model_resolve_ms` excludes peer-wait time.
          if (!modelUse.immediate) {
            serverLoadOwner = modelUse.owner;
            serverLoadWaitMs = modelUse.waitMs;
            serverModelResolveMs = modelUse.ownMs;
          }
        } else {
          await runResolve?.();
          serverModelResolveMs = Date.now() - resolveStartedAt;
        }
      } catch (err) {
        if (err instanceof ModelLoadCancelledError || isTransportDisconnected()) {
          return;
        }
        sendAnthropicInternalError(res, err instanceof Error ? err.message : 'Failed to resolve model');
        return;
      }
      if (isTransportDisconnected()) {
        abortController.abort();
        return;
      }
    }
    // NOTE: the permit is NOT released here. The request must stay counted
    // through the remaining pre-lock work until `withExclusive` consumes
    // the permit at placement. Only bail-out exits release.

    const model = registry.get(body.model);
    if (!model) {
      sendAnthropicNotFound(res, `Model "${body.model}" not found`);
      return;
    }

    // The lease keeps the binding's FIFO `execLock` chain alive across every
    // await — a concurrent `unregister()` + `register(sameModel)` would otherwise
    // tear down the old `SessionRegistry` and race two independent mutex chains
    // against one shared native model. Must be released in the `finally` below.
    const lease = registry.acquireDispatchLease(body.model);
    if (!lease) {
      sendAnthropicInternalError(res, 'session registry missing for registered model');
      return;
    }
    const leaseModel = lease.model;
    acquiredLeaseModel = leaseModel;
    if (modelLoadAdmission) {
      try {
        preDispatchAdmission = modelLoadAdmission.transferToResident(lease.registry);
      } catch (err) {
        if (err instanceof QueueFullError) {
          sendAnthropicRateLimit(res, `${err.message}. Retry after 1s.`);
          return;
        }
        throw err;
      }
    }

    // "Could not process image" with a 400 is what makes the agent strip the request's images and retry.
    const hasImages = mappedMessages.some((message) => (message.images?.length ?? 0) > 0);
    if (hasImages && leaseModel.supportsImages?.() !== true) {
      sendAnthropicBadRequest(res, `Could not process image: the model "${body.model}" does not take images.`);
      return;
    }
    if (hasImages) {
      armAbortListeners();
      try {
        await validateRequestImagesAsync(mappedMessages, { signal: abortController.signal });
      } catch {
        if (abortController.signal.aborted) {
          return;
        }
        sendAnthropicBadRequest(res, 'Could not process image');
        return;
      }
    }

    const sessionReg: SessionRegistry = lease.registry;
    // Resolve server/effort thinking budgets against the leased model's
    // canonical family so `AlwaysOnBudgetFromEffort` families (LFM2,
    // Muse-Glimmer 1.0, K2-Horizon) keep their 256-token `low` cap instead of
    // having the host's 12,000-token safety cap override it, while Muse-Glimmer
    // 1.5 (native `reasoning_effort_map` with `xhigh`) keeps native effort
    // control without a forced 256-token cap on `low`.
    const nativeReasoningEffort =
      lease.modelFamily === 'muse_glimmer' &&
      (lease.reasoningEfforts?.some((option) => option.value === 'xhigh') ?? false);
    let effectiveBaseConfig = baseMappedConfig;
    if (
      nativeReasoningEffort &&
      preflightCheckpointEfforts === undefined &&
      body.extra_body?.reasoning_effort !== undefined &&
      preflightLevelsFamily === 'muse_glimmer'
    ) {
      const remapped = applyClaudeCodeTitleFastPath(
        mapAnthropicRequest({ ...body, messages: [], system: undefined }, preflightLevelsFamily, lease.reasoningEfforts)
          .config,
        body,
      );
      const {
        reasoningEffort: _dropEffort,
        thinkingTokenBudget: _dropBudget,
        includeReasoning: _dropInclude,
        ...preserved
      } = baseMappedConfig;
      effectiveBaseConfig = {
        ...preserved,
        ...(remapped.reasoningEffort !== undefined ? { reasoningEffort: remapped.reasoningEffort } : {}),
        ...(remapped.thinkingTokenBudget !== undefined ? { thinkingTokenBudget: remapped.thinkingTokenBudget } : {}),
        ...(remapped.includeReasoning !== undefined ? { includeReasoning: remapped.includeReasoning } : {}),
      };
    }
    const thinking = applyServerThinking(
      effectiveBaseConfig,
      serverThinking,
      lease.modelFamily,
      sessionReg.defaultSamplingConfig?.thinkingTokenBudget,
      nativeReasoningEffort,
    );
    mappedConfig = applyOutputTokenLimit(thinking.config, sessionReg.outputTokenLimit);
    // Snapshot the monotonic instance id so the in-mutex re-read can detect a
    // hot-swap that lands between lease acquisition and mutex entry. Unlike
    // `/v1/responses`, the Anthropic handler has no stored-identity check
    // downstream to catch the race later.
    const preLockInstanceId: number = lease.instanceId;

    // `mapAnthropicRequest` already ran (and succeeded) above as a cheap
    // pre-flight gate before `resolveModel` so a malformed request can't
    // trigger a multi-second model load just to 400 a moment later.
    const messages: ChatMessage[] = mappedMessages;
    const config: ChatConfig = mappedConfig;
    const stopSequences: string[] = mappedStopSequences;
    // Stamp the requesting alias so the shared model wrapper attributes the
    // turn to the name the client used, not the binding's first registration.
    (config as TracedChatConfig).modelAlias = body.model;
    stampClient(config as TracedChatConfig, httpReq?.headers);

    // Canonicalize every assistant fan-out's trailing tool block against its
    // declared sibling order. Several native session backends pair tool results
    // to fan-out calls POSITIONALLY (not by id), so caller-reversed sibling
    // results would silently bind to the wrong call. `'anthropic'` selects
    // error-message vocabulary (`tool_result` / `tool_use_id`).
    const historyError = validateAndCanonicalizeHistoryToolOrder(messages, 'anthropic');
    if (historyError !== null) {
      sendAnthropicBadRequest(res, historyError);
      return;
    }

    // The system prompt is baked into `messages` and replayed via `startFromHistory`,
    // so it cannot leak across requests. We still pass a canonicalized form to
    // `getOrCreate` to keep the registry API uniform with `/v1/responses`. The
    // helper is shared with `mapAnthropicRequest`'s system loop so the cache-key
    // view and the mapped messages can never drift — both drop the rotating
    // Anthropic billing-header block (cf. `canonicalizeSystemForCacheKey`).
    const requestedSystem = canonicalizeSystemForCacheKey(body.system);

    // Per-model execution mutex. Every dispatch through `/v1/messages` serializes
    // with every dispatch through `/v1/responses` for the same model binding.
    // The native `SessionCapableModel` is a single mutable resource (shared
    // `cached_token_history` / `caches`), so two concurrent `primeHistory` +
    // `startFromHistory` would clobber each other's KV state.
    //
    // Arm the AbortController now (no-op if already armed for image preflight).
    // Streaming wrappers in `@mlx-node/lm` plumb this signal through
    // `_runChatStream` to cancel the native `ChatStreamHandle` and unblock the
    // pending `waitForItem()` on disconnect.
    armAbortListeners();
    const streamSignal: AbortSignal = abortController.signal;

    // Bracket the native-model dispatch with the idle sweeper.
    // Scoped here (past validation, before any native prefill /
    // decode) so purely observational endpoints and pre-validation
    // rejections do not push the sweeper's pending-drain timer out.
    //
    // Attach the terminal-event listeners BEFORE any `await` — the
    // round-4 fix for a leak where a fast terminal event fired
    // before the outer `finally` attached its listeners, leaving
    // `inFlight` pinned above zero. `finalizeIdleRequest` is
    // idempotent (guarded by `idleRequestEnded`) so whichever path
    // wins — listeners, outer `finally`, or a pre-dispatch early
    // return — the decrement fires exactly once.
    idleSweeper?.beginRequest();
    idleRequestStarted = true;
    res.once('finish', onFinalizeEvent);
    res.once('close', onFinalizeEvent);
    res.once('error', onFinalizeEvent);
    idleListenersAttached = true;

    try {
      const mutexQueuedAt = Date.now();
      const runInference = () => {
        return withAdmissionControlledInference(sessionReg, preDispatchAdmission, async () => {
          const serverTiming: ServerTimingForUsage = {
            server_model_resolve_ms: serverModelResolveMs,
            server_load_wait_ms: serverLoadWaitMs,
            server_load_owner: serverLoadOwner,
            server_queue_ms: Date.now() - mutexQueuedAt,
            server_pre_inference_ms: Date.now() - handlerStartedAt,
            ...resolveServerTuningForUsage(),
          };
          (config as TracedChatConfig).turnMeta = {
            endpoint: 'messages',
            queueMs: serverTiming.server_queue_ms,
            loadWaitMs: serverLoadWaitMs,
            resolveMs: serverModelResolveMs,
            preDispatchMs: serverTiming.server_pre_inference_ms,
            handlerStartedAt,
            ...(thinking.from === undefined ? {} : { thinkingBudgetFrom: thinking.from }),
          };
          // Hot-swap race guard. `ModelRegistry.register()` is not coordinated with
          // `withExclusive`, so a concurrent re-register of the same friendly name
          // could silently dispatch this request through a stale model. Any drift
          // from the pre-lock snapshot is fatal.
          const lockedSessionReg = registry.getSessionRegistry(body.model);
          const lockedInstanceId = registry.getInstanceId(body.model);
          if (
            lockedSessionReg === undefined ||
            lockedInstanceId === undefined ||
            lockedSessionReg !== sessionReg ||
            lockedInstanceId !== preLockInstanceId
          ) {
            sendAnthropicBadRequest(
              res,
              `Model "${body.model}" binding changed while the request was queued behind the per-model ` +
                `execution mutex. A concurrent register() re-pointed the name at a different model instance ` +
                `(or released it entirely) while this waiter was parked, so the session registry and instance ` +
                `id captured before the mutex wait no longer match the live binding. Dispatching anyway would ` +
                `service this request through a stale model object — a silent cross-model handoff. Retry the ` +
                `request — if the swap was intentional, the new binding will service the retry cleanly.`,
            );
            return;
          }

          // Per-model session selection for `/v1/messages` reuse.
          //
          // Two paths, gated on whether the underlying native model has
          // the block-paged KV cache adapter active
          // (`hasBlockPagedCache()` — captured at load time from
          // `<Inner>::paged_adapter.is_some()` and surfaced by the
          // `SessionCapableModel` structural interface):
          //
          //   * **Paged-active** (Qwen3 + LFM2 + Gemma4 today; Qwen3.5
          //     dense + Qwen3.5 MoE once their perf trade-off is
          //     decided). Allocate a fresh `ChatSession` per request via
          //     `createFreshSession()`, do NOT touch the warm slot.
          //     Cross-turn / cross-conversation prefix reuse is handled
          //     entirely by the native `BlockAllocator`'s prefix-hash
          //     table: SYS blocks shared across requests are refcounted
          //     transparently, so two parallel `/v1/messages` requests
          //     sharing a system prompt both run on distinct
          //     `ChatSession` objects but reference the SAME physical
          //     KV blocks. The JS-side warm slot would only serialize
          //     them and force one into cold replay.
          //
          //   * **Non-paged** (Qwen3.5 dense + MoE — default-OFF pending
          //     a perf decision against the compiled C++ flat path;
          //     the Qianfan-OCR VLM — no adapter wired). Fall through to
          //     `getOrCreateWarmAny`, which is the ONLY cross-conversation
          //     reuse mechanism these models have. The Anthropic Messages
          //     API is stateless on the wire (no `previous_response_id`,
          //     clients don't propagate `prompt_cache_key`), so without
          //     the warm slot every turn is a full cold start.
          //
          // The `hasBlockPagedCache?()` getter is optional on the
          // structural interface so the `QianfanOCRModel` VLM (which
          // has no paged-adapter wiring) still satisfies the type
          // contract — a missing getter falls into the non-paged branch
          // here.
          //
          // Adoption stays keyed by the literal sentinel
          // `MESSAGES_WARM_SLOT_ID = '__msg_warm__'`. The Anthropic
          // Messages API never produces a `previous_response_id` clients
          // could echo back (and the OpenAI side mints `resp_*` ids),
          // so cross-endpoint capture via tier-1 is impossible by
          // construction — no `/v1/responses` request can collide with
          // the sentinel through the tier-1 path.
          //
          // The two endpoints DO share the single warm slot under the
          // registry's single-warm invariant on the non-paged path: a
          // `/v1/messages` turn following a `/v1/responses` turn can
          // evict (and vice versa). On the paged path neither side
          // touches the warm slot, so cross-endpoint contention
          // disappears.
          //
          // The `prompt_cache_key` request field is still NOT exposed
          // on this endpoint. Cross-conversation block-level cache
          // reuse on paged-active models is now driven by native
          // content-addressing instead of the JS warm slot, so adding
          // the field is no longer a prerequisite for that use case.
          // H2 pre-dispatch disconnect check, streaming and non-streaming.
          // A client that vanished while this request was parked behind
          // the per-model mutex must not start a native turn: even an
          // immediately-cancelled stream still resets the session and
          // runs native cache resets / the first prefill chunk. Checked
          // BEFORE the warm-slot lease so no session state is consumed
          // or mutated — the early return composes with the permit
          // lifecycle exactly like the binding-changed return above
          // (the pre-dispatch permit was already consumed atomically by
          // `withExclusive`; the outer `finally` release is an
          // idempotent no-op after handoff).
          if (streamSignal.aborted) {
            return;
          }

          const pagedActive = leaseModel.hasBlockPagedCache?.() === true;
          const lookup = pagedActive
            ? sessionReg.createFreshSession()
            : sessionReg.getOrCreateWarmAny(requestedSystem, config.cacheSalt ?? null);
          const session = lookup.session;
          await sessionReg.flushPendingDisposals();
          let sessionRetained = false;
          // `X-Session-Cache` observability header.
          //
          // Non-paged path:
          //   * Non-streaming: set the optimistic `prefix_hit` value
          //     BEFORE dispatch on `lookup.hit` (so the header is on the
          //     wire even if the dispatch throws) and demote
          //     post-dispatch to `fresh` when the warm slot was leased
          //     but native prefix reuse did not actually happen
          //     (`result.cachedTokens === 0`). `res.end` has not fired
          //     yet, so the overwrite still lands on the wire.
          //   * Streaming: emits `streaming` to signal the authoritative
          //     post-dispatch value rides on the SSE stream
          //     (`message_delta.usage.cache_read_input_tokens` and the
          //     `X-Cached-Tokens` HTTP trailer, set below in
          //     `handleStreamingNative` once `terminalCachedTokens` is
          //     known). Reporting `fresh` here would be a lie — the
          //     paged engine routinely returns `cachedTokens > 0` on
          //     turn-2+ and the prior `'fresh'` default falsely advertised
          //     a cache miss. The previous comment documented this as
          //     intentional but it was a logging bug.
          //
          // Paged path:
          //   * Non-streaming: `lookup.hit` is always `false` (we
          //     `createFreshSession`); the post-dispatch promotion
          //     branch flips `prefix_hit` when the native engine
          //     reports `cachedTokens > 0`, which is the authoritative
          //     signal that the block allocator's content-addressed
          //     reuse picked up shared SYS blocks on this turn.
          //   * Streaming: same `streaming` value as non-paged; the SSE
          //     `usage.cache_read_input_tokens` field carries the
          //     authoritative value.
          //
          // Header values: `'fresh' | 'prefix_hit' | 'streaming'`. The
          // `'streaming'` value tells operators to read the SSE
          // `message_delta.usage.cache_read_input_tokens` for the
          // resolved cache-hit count (or `X-Cached-Tokens` trailer if
          // the client supports HTTP trailers).
          let sessionCacheStatus: 'fresh' | 'prefix_hit' | 'streaming' =
            body.stream === true ? 'streaming' : lookup.hit ? 'prefix_hit' : 'fresh';
          res.setHeader('X-Session-Cache', sessionCacheStatus);
          // HTTP/1.1 chunked-encoding trailer announcement for streaming.
          // The actual value is filled in by `handleStreamingNative`
          // once it has captured `terminalCachedTokens` from the final
          // SSE chunk.
          if (body.stream === true) {
            res.setHeader('Trailer', 'X-Cached-Tokens');
          }

          // Outer catch branches on `responseMode` (not `res.headersSent`, which
          // flips in `writeHead` before the body lands) so a crash after
          // `writeHead(application/json)` cannot leak SSE frames into a JSON body.
          const visibility = createVisibility();
          // Splash `RuntimeCall.started`: journaled from dispatch to its end.
          const endTurn = turnFingerprint === null ? null : (turnJournal?.begin(turnFingerprint) ?? null);

          try {
            if (body.stream === true) {
              // On the paged path the underlying native cache is the
              // sole reuse mechanism, so preserve it even though the JS
              // `ChatSession` is freshly allocated. The native paged
              // adapter validates reuse by token/hash before any cached
              // prefix is trusted, and the MoE GDN checkpoint layer now
              // follows the same content-checked policy. Non-paged keeps
              // the original `!lookup.hit` semantics so only warm-slot
              // hits preserve native cache.
              const resetNativeCache = pagedActive ? false : !lookup.hit;
              const outcome = await runSessionStreaming(session, messages, config, streamSignal, resetNativeCache);
              const streamResult = await handleStreamingNative(
                res,
                outcome.stream,
                body,
                outcome.wasCommitted,
                httpReq,
                visibility,
                config.includeReasoning ?? config.reasoningEffort !== 'none',
                stopSequences,
                outcome.outputClampedToContext,
                serverTiming,
                outcome.control,
                outcome.stop,
              );
              // Warm-slot adopt/drop only applies to the non-paged
              // path. On the paged path the JS-side warm slot plays no
              // role (block reuse is content-addressed in native), so
              // we never touch it. The fresh `ChatSession` is explicitly
              // disposed in the `finally` below so its native scheduler owner
              // and live paged request are released before the handler leaves
              // the admission lane; GC alone cannot perform that native
              // lifecycle transition.
              //
              // Non-paged dual-gate adopt: BOTH the producer-side commit
              // signal (`outcome.wasCommitted()`, which reads
              // `session.turns` bumped in `startFromHistoryStream`'s
              // `finally`) AND the handler-side success signal
              // (`streamResult.ok`, true only when we reached the clean
              // `message_stop` terminal) must be true to adopt. The
              // producer's `finally` runs on every break — including
              // client abort, mid-decode throw, and
              // `finishReason=error` — so `wasCommitted()` alone is NOT
              // sufficient: it can return `true` after the SSE side
              // emitted an `error` terminal (not re-thrown by
              // `handleStreamingNative`), leaving a session whose
              // observable wire state is failure but whose `turns`
              // counter advanced. Adopting in that window would seed the
              // warm slot with a session the next request can lease but
              // whose history does not match what the client received.
              //
              // Mirrors `responses.ts` (around line 3277) where the
              // analogous gate combines `committed`, `handlerError`, and
              // `streamFailureMode === null` — the producer-side commit
              // and a clean handler-side terminal must both hold before
              // the session is reachable from a subsequent request.
              if (!pagedActive) {
                if (streamResult.ok && outcome.wasCommitted() && !streamResult.suppressedToolCalls) {
                  sessionReg.adopt(MESSAGES_WARM_SLOT_ID, session, requestedSystem, null, config.cacheSalt ?? null);
                  sessionRetained = true;
                } else {
                  sessionReg.drop(MESSAGES_WARM_SLOT_ID);
                }
              }
            } else {
              // See the streaming branch above for the rationale on
              // preserving native cache on the paged path.
              const resetNativeCache = pagedActive ? false : !lookup.hit;
              // Non-streaming cancellation (H2): `streamSignal` threads
              // through `ChatSession.startFromHistory` into the normal public
              // method; the wrapper maps it to the internal native operation — a mid-turn
              // disconnect flips the controller, the native turn unwinds
              // at the next safepoint, and the dispatch rejects with
              // "chat session cancelled" (routed through the catch below:
              // warm slot dropped, nothing persisted). The
              // disconnect-aware skip inside `handleNonStreaming` /
              // `endJson` remains the last line of defense for a
              // disconnect racing the final flush.
              const outcome = await runSessionNonStreaming(
                session,
                messages,
                config,
                resetNativeCache,
                streamSignal,
                stopSequences,
              );
              const result = outcome.result;
              // Re-classify the `X-Session-Cache` header.
              //
              // Non-paged: a warm-slot hit that did NOT actually produce
              // native prefix reuse (`cachedTokens === 0` — e.g.
              // tokenizer change, system prompt drift squeaking past
              // the byte-equal compare via some upstream rewrite) gets
              // demoted from `prefix_hit` back to `fresh`.
              //
              // Paged: `lookup.hit` is always `false` so we entered
              // with `sessionCacheStatus = 'fresh'`. Promote to
              // `prefix_hit` when the native engine reports
              // `cachedTokens > 0` — that's the authoritative signal
              // that `BlockAllocator`'s content-addressed prefix lookup
              // recovered shared SYS blocks on this turn. `res.end` has
              // not fired yet (`handleNonStreaming` is what flushes via
              // `endJson`), so the overwrite still lands on the wire.
              if (lookup.hit && result.cachedTokens === 0) {
                sessionCacheStatus = 'fresh';
                res.setHeader('X-Session-Cache', sessionCacheStatus);
              } else if (pagedActive && result.cachedTokens > 0) {
                sessionCacheStatus = 'prefix_hit';
                res.setHeader('X-Session-Cache', sessionCacheStatus);
              }
              // Companion `X-Cached-Tokens` header: emitted only when
              // reuse genuinely happened, so operators can spot a stale
              // `prefix_hit` claim from telemetry alone.
              if (result.cachedTokens > 0) {
                res.setHeader('X-Cached-Tokens', String(result.cachedTokens));
              }
              await handleNonStreaming(
                res,
                result,
                body,
                visibility,
                stopSequences,
                outcome.outputClampedToContext,
                serverTiming,
                outcome.deltaStop,
              );
              // Non-paged success: adopt the warm slot only when the
              // dispatch actually committed. Mirrors the streaming-side
              // dual-gate at `streamResult.ok && outcome.wasCommitted()`
              // above and the sibling `/v1/responses` adopt gate, so the
              // local invariant — "never adopt an uncommitted session"
              // — is enforced by the same check on both wire formats and
              // both endpoints. Today every native failure throws (and
              // routes through the inner catch below), so the gate is
              // dead code on the current Rust paths; it defends the
              // invariant LOCALLY so a future native change that
              // resolves `chat_session_start_sync` with
              // `Ok(finish_reason="error")` cannot silently poison the
              // warm slot. Drop on the uncommitted branch matches the
              // streaming-side `else { drop(...) }` so the sentinel does
              // not accumulate stale entries from earlier turns.
              //
              // Paged success: never adopt — block-level reuse is
              // already in the native cache, and adopting would
              // re-introduce the cross-endpoint warm-slot eviction
              // that paged is supposed to eliminate.
              if (!pagedActive) {
                if (outcome.committed && !hasSuppressedToolCalls(result, body)) {
                  sessionReg.adopt(MESSAGES_WARM_SLOT_ID, session, requestedSystem, null, config.cacheSalt ?? null);
                  sessionRetained = true;
                } else {
                  sessionReg.drop(MESSAGES_WARM_SLOT_ID);
                }
              }
            }
          } catch (err) {
            // A failed turn on the non-paged path must not leave a
            // poisoned warm slot for the next request to lease — drop
            // the sentinel before emitting the error response.
            // Streaming half-failures are already covered by the
            // `wasCommitted()` gate above; this catch handles
            // non-streaming throws and any pre-handler failures from
            // the streaming path. The paged path never adopts, so the
            // drop is a no-op there but kept unconditional for
            // simplicity (the registry treats `drop` of an absent key
            // as a no-op).
            sessionReg.drop(MESSAGES_WARM_SLOT_ID);
            const message = err instanceof Error ? err.message : 'Unknown error during inference';
            if (visibility.responseMode === null) {
              if (retryableErrorCode(err) !== null) {
                sendAnthropicOverloaded(res, message);
              } else if (isImageProcessingError(err)) {
                sendAnthropicBadRequest(res, 'Could not process image');
              } else if (isContextCapacityError(err) || isCapacityExhaustedError(err)) {
                sendAnthropicBadRequest(res, message);
              } else {
                sendAnthropicInternalError(res, message);
              }
            } else if (visibility.responseMode === 'json') {
              // Already committed to JSON — destroy the socket rather than corrupt the body.
              try {
                res.destroy(err instanceof Error ? err : new Error(message));
              } catch {
                // Socket may already be gone.
              }
            } else {
              // SSE: best-effort streaming `error`, but only if no terminal landed
              // (a double terminal would confuse the client state machine).
              if (!visibility.terminalEmitted) {
                writeFallbackErrorSSE(res, 'error', {
                  error: { type: retryableErrorCode(err) === null ? 'api_error' : 'overloaded_error', message },
                });
              }
              try {
                endSSE(res);
              } catch {
                // Already closed.
              }
            }
          } finally {
            endTurn?.();
            // Every session that was not retained in the warm registry owns
            // request-local native state and must be released before leaving
            // the admission lane. Cleanup failure must not replace a terminal
            // response already delivered to the client.
            if (!sessionRetained) {
              try {
                await sessionReg.disposeSession(session);
              } catch (error) {
                console.error('[messages] failed to release an unretained chat-session cache owner:', error);
              }
            }
            await sessionReg.flushPendingDisposals();
          }
        });
      };
      await runInference();
    } catch (err) {
      // Admission-control rejection from the per-model queue cap
      // (`SessionRegistry.withExclusive` threw before chaining into
      // the FIFO). Emit Anthropic-shape HTTP 429 so clients back off
      // instead of silently piling up more waiters. The outer
      // `finally` below still detaches abort listeners and releases
      // the dispatch lease, so no per-request resources are leaked.
      //
      // Any other error continues to propagate so an abnormal failure
      // still routes through the handler's existing error paths.
      if (err instanceof QueueFullError) {
        if (!res.headersSent) {
          sendAnthropicRateLimit(res, `${err.message}. Retry after 1s.`);
        }
      } else {
        throw err;
      }
    }
  } finally {
    // Balance the pre-dispatch admission on EVERY exit that never handed
    // the permit to `withExclusive`: binding-changed 400s, disconnects,
    // and any validation early-return inside the outer `try`. Idempotent
    // and a no-op after handoff, so the unconditional call is safe.
    preDispatchAdmission?.release();
    modelLoadAdmission?.release();
    // Drop disconnect listeners so they don't pin the request past handler
    // return. Only detach if we actually attached (gated by the flag).
    if (abortListenersAttached) {
      res.removeListener('close', onAbortClose);
      res.removeListener('error', onAbortError);
      if (abortSocket != null) {
        abortSocket.removeListener('close', onAbortClose);
      }
      if (abortReq) {
        abortReq.removeListener('aborted', onAbortClose);
        abortReq.removeListener('close', onAbortReqClose);
        abortReq.removeListener('error', onAbortError);
      }
      abortListenersAttached = false;
    }
    // Release against the ORIGINAL lease model — re-reading `body.model`
    // would resolve to a possibly hot-swapped binding. A concurrent
    // `unregister()` held against this lease finalises its teardown here
    // when the in-flight counter drops to zero.
    if (acquiredLeaseModel !== undefined && !leaseReleased) {
      leaseReleased = true;
      registry.releaseDispatchLease(acquiredLeaseModel);
    }
    modelUse?.release();
    // Belt-and-suspenders: call `finalize()` unconditionally here.
    // The eagerly-attached `finish`/`close`/`error` listeners almost
    // always win the race, but we still fire here to cover
    // pathological cases where the terminal event never arrives —
    // e.g. a synthetic mock, or a pre-dispatch early return that
    // skipped the attach entirely. `finalizeIdleRequest` is
    // idempotent (guarded by `idleRequestEnded`) so the double-fire
    // is a no-op. Detach afterwards so the listeners don't pin the
    // handler scope past return.
    finalizeIdleRequest();
    if (idleListenersAttached) {
      res.removeListener('finish', onFinalizeEvent);
      res.removeListener('close', onFinalizeEvent);
      res.removeListener('error', onFinalizeEvent);
      idleListenersAttached = false;
    }
  }
}
