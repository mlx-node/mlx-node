/** Anthropic Messages API request → internal `ChatMessage[]` + `ChatConfig`. */

import type { ChatConfig, ChatMessage, PrefixBreakpointHint, ToolDefinition } from '@mlx-node/core';

import { decodeBase64Strict, isAllowedImageMediaType, MAX_REQUEST_IMAGES } from '../base64.js';
import { thinkingFor, type CheckpointEffortOption } from '../host/thinking-levels.js';
import { MAX_STOP_SEQUENCE_CHARACTERS, MAX_STOP_SEQUENCES } from '../stop-sequence-buffer.js';
import type {
  AnthropicContentBlock,
  AnthropicCountTokensRequest,
  AnthropicImageContentBlock,
  AnthropicMessagesRequest,
  AnthropicTextContentBlock,
  AnthropicToolDefinition,
  SystemBlock,
} from '../types-anthropic.js';
import { anthropicToolUseIdToInternal } from './anthropic-response.js';
import {
  applyExtraBodyMtpOverrides,
  disableThinkingForForcedToolCall,
  normalizeReasoningEffort,
  validateCacheSalt,
} from './request.js';

export { MAX_REQUEST_IMAGES };

export interface MappedAnthropicRequest {
  messages: ChatMessage[];
  config: ChatConfig;
  /**
   * Client-supplied stop strings (Anthropic `stop_sequences`), validated.
   * Carried alongside `config` because `ChatConfig` has no native stop field.
   */
  stopSequences: string[];
}

/**
 * Anthropic billing/attribution header prefix. Claude Code injects a leading
 * system block of the shape `"x-anthropic-billing-header: cc_version=...; cch=<token>;"`
 * where the `cch=` token rotates per request. Leaving this in the prompt
 * defeats prefix caching at BOTH the warm-slot gate (`getOrCreateWarmAny`,
 * which compares `requestedSystem` byte-equally) AND the native
 * token-prefix verifier inside `chatSessionStart`. We mirror vLLM's strategy
 * (`vllm/entrypoints/anthropic/serving.py`, commit 262b76a0, 2026-03-11):
 * stateless, per-block, prefix-only — drop entirely BEFORE tokenization, so
 * the model never sees the rotating token AND the byte-prefix is stable.
 *
 * Hardcoded (not configurable) and intentionally limited to this single
 * prefix to mirror vLLM's exact behaviour. The string-system branch is left
 * UNFILTERED to match upstream.
 */
const ANTHROPIC_BILLING_HEADER_PREFIX = 'x-anthropic-billing-header';

/**
 * Maximum number of candidate intra-message prefix breakpoint hints forwarded
 * to native code before tokenization. Native tokenizers validate each candidate
 * against the 2048-token threshold/spacing and apply the final 4-anchor cap
 * after filtering so tiny early `cache_control` blocks cannot crowd out a
 * valid later breakpoint (e.g. Claude Code's `<system-reminder>` split).
 */
const MAX_INPUT_PREFIX_BREAKPOINT_HINTS = 16;

function hasCacheControl(block: { cache_control?: unknown }): boolean {
  const cc = block.cache_control;
  return (
    cc != null &&
    typeof cc === 'object' &&
    typeof (cc as { type?: unknown }).type === 'string' &&
    (cc as { type: string }).type.length > 0
  );
}

interface PendingMessageHint {
  /** Zero-based index into `messages` before optional leading `system` unshift. */
  preUnshiftIndex: number;
  /** UTF-8 byte offset within `messages[preUnshiftIndex].content`. */
  byteOffset: number;
  /** True when `byteOffset === totalMessageBytes` (end of the message's text content). */
  atMessageEnd: boolean;
  /** True for an implicit leading-user multi-block split (prioritized if >16 candidates exist). */
  leadingUserSplit?: boolean;
}

/**
 * Canonicalize the Anthropic `system` field into the same string the mapper
 * bakes into the leading `system` ChatMessage. Used by both
 * `mapAnthropicRequest` (so the model never sees the billing header) and the
 * `/v1/messages` warm-slot gate cache-key derivation (so the gate matches
 * across rotating billing tokens). The two views MUST stay in sync — a
 * single source of truth prevents drift.
 *
 * Asymmetry vs. `mapAnthropicRequest`: the mapper THROWS on non-text blocks
 * (it's a request-validation gate), but this helper silently skips them.
 * Safe because `mapAnthropicRequest` runs first as a pre-flight gate, so by
 * the time the cache-key is computed, the request shape has already been
 * validated.
 */
export function canonicalizeSystemForCacheKey(system: AnthropicMessagesRequest['system']): string | null {
  if (system == null) return null;
  if (typeof system === 'string') return system;
  const parts: string[] = [];
  for (const b of system) {
    if (b.type === 'text' && !b.text.startsWith(ANTHROPIC_BILLING_HEADER_PREFIX)) {
      parts.push(b.text);
    }
  }
  // An array whose every block is stripped (e.g. a request whose only system
  // block is the rotating `x-anthropic-billing-header` line) is semantically
  // equivalent to "no system" — collapse to `null` so it (a) does NOT push an
  // empty `system` ChatMessage that the chat template wraps with two extra
  // `<|im_start|>system\n<|im_end|>\n` tokens (perturbing the prefix vs. an
  // absent-system request), and (b) compares byte-equal to `undefined` /
  // missing on the warm-slot gate (`SessionRegistry.getOrCreateWarmAny`
  // checks `entry.instructions !== requestedInstructions`, where `null !==
  // ''` would otherwise miss the slot).
  if (parts.length === 0) return null;
  return parts.join('');
}

function decodeAnthropicImageBlock(block: AnthropicImageContentBlock): Uint8Array {
  const source = (block as { source?: unknown }).source;
  if (source == null || typeof source !== 'object') {
    throw new Error('Image block is missing a valid source object');
  }
  const src = source as { type?: unknown; media_type?: unknown; data?: unknown };
  if (src.type !== 'base64') {
    throw new Error(`Unsupported image source type: "${String(src.type)}"`);
  }
  if (typeof src.media_type !== 'string' || !isAllowedImageMediaType(src.media_type)) {
    throw new Error('Could not process image');
  }
  if (typeof src.data !== 'string') {
    throw new Error('Could not process image');
  }
  return decodeBase64Strict(src.data, 'Could not process image');
}

/**
 * Resolve the text and optional image content of a `tool_result` block.
 */
function resolveToolResultContent(content?: string | (AnthropicTextContentBlock | AnthropicImageContentBlock)[]): {
  text: string;
  images?: Uint8Array[];
} {
  if (content == null) return { text: '' };
  if (typeof content === 'string') return { text: content };
  const parts: string[] = [];
  const images: Uint8Array[] = [];
  for (const b of content) {
    if (b.type === 'text') {
      parts.push(b.text);
    } else if (b.type === 'image') {
      images.push(decodeAnthropicImageBlock(b));
    } else {
      throw new Error(`Unsupported tool_result content type: "${(b as { type: string }).type}"`);
    }
  }
  return images.length > 0 ? { text: parts.join(''), images } : { text: parts.join('') };
}

/** NAPI `ToolDefinition` requires `parameters.properties` to be a JSON string. */
function mapTool(tool: AnthropicToolDefinition): ToolDefinition {
  const schema = tool.input_schema;
  return {
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      parameters: {
        type: typeof schema['type'] === 'string' ? schema['type'] : 'object',
        properties: JSON.stringify(schema['properties'] ?? {}),
        required: Array.isArray(schema['required']) ? (schema['required'] as string[]) : undefined,
      },
    },
  };
}

/**
 * `levelsFamily`: on a server with `thinkingLevels`, the family of the request's model. A level it lists maps
 * `extra_body.reasoning_effort` through its row (`host/thinking-levels.ts`), refined by `checkpointEfforts` when a
 * family hosts checkpoints with distinct native effort protocols (e.g. Muse-Glimmer 1.5 vs 1.0); any other value maps
 * as without it. `output_config.effort` is never read.
 */
export function mapAnthropicRequest(
  req: AnthropicMessagesRequest | AnthropicCountTokensRequest,
  levelsFamily?: string,
  checkpointEfforts?: readonly CheckpointEffortOption[],
): MappedAnthropicRequest {
  // Enforce the 64-image request cap before decoding any base64 payload, naming
  // the oldest image block path (Splash `dialects/anthropic.py` parity).
  const imagePaths: string[] = [];
  for (let i = 0; i < req.messages.length; i++) {
    const msg = req.messages[i];
    if (msg == null || typeof msg !== 'object' || !Array.isArray(msg.content)) continue;
    for (let j = 0; j < msg.content.length; j++) {
      const block = msg.content[j];
      if (block == null || typeof block !== 'object') continue;
      if (block.type === 'image') {
        imagePaths.push(`messages.${i}.content.${j}.image`);
      } else if (block.type === 'tool_result' && Array.isArray(block.content)) {
        for (let k = 0; k < block.content.length; k++) {
          const inner = block.content[k];
          if (inner != null && typeof inner === 'object' && inner.type === 'image') {
            imagePaths.push(`messages.${i}.content.${j}.tool_result.content.${k}.image`);
          }
        }
      }
    }
  }
  if (imagePaths.length > MAX_REQUEST_IMAGES) {
    throw new Error(`${imagePaths[0]}: requests support at most ${MAX_REQUEST_IMAGES} images`);
  }

  const messages: ChatMessage[] = [];

  // The leading system message is assembled and `unshift`ed AFTER the message
  // loop so that any `system`-role message folded out of `req.messages` (see
  // the `role === 'system'` branch below) is concatenated with the top-level
  // `system` field into a single leading system prompt. We compute the
  // top-level contribution here but defer the push.
  let topLevelSystem: string | null = null;
  const systemCacheControlOffsets: number[] = [];
  if (req.system != null) {
    if (typeof req.system === 'string') {
      topLevelSystem = req.system;
    } else {
      // Validate first — throw early on unsupported block types so the
      // request fails fast (this is the validation gate). Stripping of
      // the rotating billing-header prefix happens inside
      // `canonicalizeSystemForCacheKey`, the single source of truth
      // shared with `endpoints/messages.ts`'s `requestedSystem` cache
      // key. Routing both call sites through the same helper means
      // any future change to the strip semantics (prefix list,
      // normalization, etc.) lands in exactly one place — the mapped
      // messages and the cache-key view cannot drift.
      let sysBytes = 0;
      for (const b of req.system as SystemBlock[]) {
        if (b.type !== 'text') {
          throw new Error(`Unsupported system block type: "${(b as { type: string }).type}"`);
        }
        if (!b.text.startsWith(ANTHROPIC_BILLING_HEADER_PREFIX)) {
          sysBytes += Buffer.byteLength(b.text, 'utf8');
          if (hasCacheControl(b) && sysBytes > 0) {
            systemCacheControlOffsets.push(sysBytes);
          }
        }
      }
      // Helper returns `null` when every block was stripped (e.g. a
      // request whose only system block is the rotating
      // `x-anthropic-billing-header` line). An all-stripped array is
      // semantically equivalent to "no system", so it contributes
      // nothing — emitting `{ role: 'system', content: '' }` would
      // otherwise have the chat template wrap it with two extra
      // `<|im_start|>system\n<|im_end|>\n` tokens, perturbing the
      // prefix vs. an absent-system request and breaking prefix
      // caching across the two semantically-equivalent shapes.
      topLevelSystem = canonicalizeSystemForCacheKey(req.system);
    }
  }

  // Text folded out of any `system`-role message(s) in `req.messages`, in
  // encounter order. Anthropic has no system role in `messages`, but Claude
  // Code hooks inject one; its content is positionless "additional context"
  // so we fold it into the leading system prompt regardless of position.
  const foldedSystemParts: string[] = [];
  const pendingHints: PendingMessageHint[] = [];
  let inLeadingUserRun = true;

  for (const msg of req.messages) {
    const { role, content } = msg;

    if (role === 'user') {
      if (typeof content === 'string') {
        messages.push({ role: 'user', content });
      } else {
        // An Anthropic user turn may carry either pure text/image blocks,
        // or a contiguous prefix of `tool_result` blocks optionally followed
        // by trailing text/image blocks. Interleaving text/image BEFORE a
        // tool_result is rejected — we cannot preserve author intent and
        // fan-out ordering without silently reordering the caller's blocks.
        // Caller-relative order within a tool_result prefix is preserved;
        // `validateAndCanonicalizeHistoryToolOrder` reorders later if needed.
        const toolResults: {
          toolCallId: string;
          content: string;
          isError: boolean;
          images?: Uint8Array[];
        }[] = [];
        const trailingText: string[] = [];
        const trailingTextCacheControl: boolean[] = [];
        const trailingImages: Uint8Array[] = [];
        let seenNonToolResult = false;
        let seenToolResult = false;
        // The flat `ChatMessage` shape cannot represent a text block that
        // appears AFTER an image block in the same turn — the downstream
        // Jinja serializer always places text before images. Reject that
        // interleaving up front rather than silently reordering it and
        // changing the caller's intent. This parallels the identical
        // guard in `request.ts:resolveMessageContent` for the
        // `/v1/responses` mapper.
        let seenImage = false;

        for (const block of content as AnthropicContentBlock[]) {
          if (block.type === 'tool_result') {
            if (seenNonToolResult) {
              throw new Error(
                'Unsupported: tool_result blocks must appear as a contiguous prefix of the user ' +
                  'turn, before any text or image blocks. Interleaving a text/image block before a ' +
                  'tool_result would require reordering the caller-supplied blocks and silently ' +
                  'changing authorship.',
              );
            }
            seenToolResult = true;
            const resolved = resolveToolResultContent(block.content);
            // Anthropic clients echo back the same `toolu_<uuid>` we
            // emitted on the prior assistant turn. Translate it back to
            // the internal `call_<uuid>` shape so the native session
            // store's tool_call_id lookup (which sees the original
            // `call_*` id) still matches. Ids that lack the `toolu_`
            // prefix (legacy callers that already speak the internal
            // shape) pass through unchanged.
            toolResults.push({
              toolCallId: anthropicToolUseIdToInternal(block.tool_use_id),
              content: resolved.text,
              isError: block.is_error === true,
              ...(resolved.images ? { images: resolved.images } : {}),
            });
          } else if (block.type === 'text') {
            if (seenImage) {
              throw new Error(
                'Unsupported: text block after an image block in the same user turn is not representable ' +
                  'in the internal message model. The flat ChatMessage shape and the Jinja serializer both ' +
                  'place all text before all images, so any mapping would silently reorder your content. ' +
                  'Place all text blocks before any image blocks, or split across separate user turns.',
              );
            }
            seenNonToolResult = true;
            trailingText.push(block.text);
            trailingTextCacheControl.push(hasCacheControl(block));
          } else if (block.type === 'image') {
            seenNonToolResult = true;
            seenImage = true;
            trailingImages.push(decodeAnthropicImageBlock(block));
          } else {
            throw new Error(`Unsupported content block type: "${block.type}"`);
          }
        }

        if (seenToolResult) {
          inLeadingUserRun = false;
          // The structured `isError` field on the internal `ChatMessage`
          // is the authoritative signal of tool-call failure (mirroring
          // the existing `toolCallId` pattern). Pass `tr.content`
          // through verbatim — no JSON envelope, no in-band marker — and
          // surface the error condition via the dedicated structured
          // field. The Rust-side wire-format renderers (Jinja serializer
          // for the cold-start path, ChatML formatter for the fallback
          // template) inject a short model-facing `[tool error]` cue
          // into the prompt when `isError === true`, but the
          // `ChatMessage.content` itself stays byte-for-byte equal to
          // the original payload so a successful tool result whose
          // content happens to start with the same marker text cannot
          // be confused with an errored one on read-back. Neither
          // mlx-lm nor mlx-vlm have a precedent for an in-band marker
          // here; the structured-field approach matches how
          // `toolCallId` is plumbed and survives round-tripping cleanly.
          for (const tr of toolResults) {
            const msg: ChatMessage = {
              role: 'tool',
              content: tr.content,
              toolCallId: tr.toolCallId,
            };
            if (tr.isError) {
              msg.isError = true;
            }
            if (tr.images && tr.images.length > 0) {
              msg.images = tr.images;
            }
            messages.push(msg);
          }
          // Trailing suffix after a tool_result prefix: emit as a follow-up user
          // message using the same text-before-images rules as pure user turns.
          const hasTrailingText = trailingText.length > 0;
          const hasTrailingImages = trailingImages.length > 0;
          if (hasTrailingText || hasTrailingImages) {
            const trailingMsgIndex = messages.length;
            const trailingMsg: ChatMessage = { role: 'user', content: trailingText.join('') };
            if (hasTrailingImages) {
              trailingMsg.images = trailingImages;
            }
            messages.push(trailingMsg);
            if (hasTrailingText && !hasTrailingImages) {
              let offset = 0;
              const blockEndOffsets: number[] = [];
              for (const text of trailingText) {
                offset += Buffer.byteLength(text, 'utf8');
                blockEndOffsets.push(offset);
              }
              const totalBytes = offset;
              for (let k = 0; k < trailingText.length; k++) {
                if (trailingTextCacheControl[k]) {
                  const endOffset = blockEndOffsets[k]!;
                  if (endOffset > 0) {
                    pendingHints.push({
                      preUnshiftIndex: trailingMsgIndex,
                      byteOffset: endOffset,
                      atMessageEnd: endOffset === totalBytes,
                    });
                  }
                }
              }
            }
          }
        } else {
          // Pure text/image user turn — always emit exactly one `user` message, even if empty.
          const userMsgIndex = messages.length;
          const userMsg: ChatMessage = { role: 'user', content: trailingText.join('') };
          if (trailingImages.length > 0) {
            userMsg.images = trailingImages;
          }
          messages.push(userMsg);
          if (trailingImages.length === 0 && trailingText.length > 0) {
            let offset = 0;
            const blockEndOffsets: number[] = [];
            for (const text of trailingText) {
              offset += Buffer.byteLength(text, 'utf8');
              blockEndOffsets.push(offset);
            }
            const totalBytes = offset;
            // Claude Code packs a large static `<system-reminder>` and the live
            // user query as separate text blocks inside the leading user turn.
            // Preserve the split right before the final text block.
            if (inLeadingUserRun && trailingText.length >= 2) {
              const beforeLast = blockEndOffsets[trailingText.length - 2]!;
              if (beforeLast > 0 && beforeLast < totalBytes) {
                pendingHints.push({
                  preUnshiftIndex: userMsgIndex,
                  byteOffset: beforeLast,
                  atMessageEnd: false,
                  leadingUserSplit: true,
                });
              }
            }
            for (let k = 0; k < trailingText.length; k++) {
              if (trailingTextCacheControl[k]) {
                const endOffset = blockEndOffsets[k]!;
                if (endOffset > 0) {
                  pendingHints.push({
                    preUnshiftIndex: userMsgIndex,
                    byteOffset: endOffset,
                    atMessageEnd: endOffset === totalBytes,
                  });
                }
              }
            }
          }
        }
      }
    } else if (role === 'assistant') {
      inLeadingUserRun = false;
      if (typeof content === 'string') {
        messages.push({ role: 'assistant', content });
      } else {
        // Collapse into a single assistant message. The internal shape does not
        // support text-after-tool_use ordering, so interleaved shapes are rejected.
        let text = '';
        let textBytes = 0;
        const assistantCacheControlOffsets: number[] = [];
        let reasoningContent: string | undefined;
        const toolCalls: { id: string; name: string; arguments: string }[] = [];
        let seenToolUse = false;

        for (const block of content as AnthropicContentBlock[]) {
          if (block.type === 'text') {
            if (seenToolUse) {
              throw new Error('Text blocks after tool_use blocks are not supported in assistant messages');
            }
            text += block.text;
            textBytes += Buffer.byteLength(block.text, 'utf8');
            if (hasCacheControl(block) && textBytes > 0) {
              assistantCacheControlOffsets.push(textBytes);
            }
          } else if (block.type === 'thinking') {
            reasoningContent = (reasoningContent ?? '') + block.thinking;
          } else if (block.type === 'tool_use') {
            seenToolUse = true;
            // Anthropic clients echo back the `toolu_<uuid>` we emitted
            // on the prior assistant turn. Translate to the internal
            // `call_<uuid>` shape so the native session store and the
            // Qwen chat template paths see a consistent id family.
            toolCalls.push({
              id: anthropicToolUseIdToInternal(block.id),
              name: block.name,
              arguments: JSON.stringify(block.input),
            });
          } else {
            throw new Error(`Unsupported assistant content block type: "${block.type}"`);
          }
        }

        const assistantMsgIndex = messages.length;
        const assistantMsg: ChatMessage = { role: 'assistant', content: text };
        if (reasoningContent != null) {
          assistantMsg.reasoningContent = reasoningContent;
        }
        if (toolCalls.length > 0) {
          assistantMsg.toolCalls = toolCalls;
        }
        messages.push(assistantMsg);
        for (const endOffset of assistantCacheControlOffsets) {
          if (endOffset > 0) {
            pendingHints.push({
              preUnshiftIndex: assistantMsgIndex,
              byteOffset: endOffset,
              atMessageEnd: endOffset === textBytes,
            });
          }
        }
      }
    } else if (role === 'system') {
      // `system` is not a role in the Anthropic Messages spec, but Claude
      // Code's SessionStart hooks (e.g. superpowers) inject a
      // `{ role: 'system' }` message carrying "additional context" into the
      // `messages` array. Rather than rejecting the request (HTTP 400), fold
      // its text into the leading system prompt (assembled after the loop).
      //
      // CONTRACT — position-agnostic hoist (deliberate): a `system`-role
      // message is folded to the SINGLE leading system prompt regardless of
      // where it appears in `messages`. This is intentional, not incidental:
      //   1. The Anthropic wire format has no positional `system` role, so
      //      any `{ role: 'system' }` here is non-spec tooling injection with
      //      no defined positional semantics to preserve.
      //   2. The only known producer (Claude Code SessionStart hooks) emits
      //      positionless "additional context" — conceptually system-level,
      //      not a turn-point instruction.
      //   3. The internal `ChatMessage`/`primeHistory` pipeline represents
      //      only a SINGLE leading system message; a mid-history system turn
      //      is not representable, so hoisting is the sole non-rejecting
      //      option. Multiple system-role messages accumulate in encounter
      //      order (handled at assembly below).
      if (typeof content === 'string') {
        foldedSystemParts.push(content);
      } else {
        let text = '';
        for (const block of content as AnthropicContentBlock[]) {
          if (block.type !== 'text') {
            throw new Error(`Unsupported content block type "${block.type}" in system-role message`);
          }
          text += block.text;
        }
        foldedSystemParts.push(text);
      }
    } else {
      throw new Error(`Unsupported message role: "${role as string}"`);
    }
  }

  // Assemble the single leading system prompt from the top-level `system`
  // field plus any folded `system`-role message text. Joined with `'\n\n'`
  // between distinct contributions (a single string when there is only one),
  // so a request with ONLY a top-level system — the overwhelmingly common
  // case — stays byte-identical to the pre-folding behaviour.
  //
  // Empty folded contributions are dropped so an empty hook context message
  // ({ role: 'system', content: '' }) neither corrupts a real top-level
  // system prompt with a trailing `'\n\n'` separator nor synthesises a bare
  // empty system message. The top-level `system` field itself is preserved
  // verbatim (an explicit empty string still emits, matching prior behaviour).
  const systemParts: string[] = [];
  if (topLevelSystem !== null) {
    systemParts.push(topLevelSystem);
  }
  for (const part of foldedSystemParts) {
    if (part.length > 0) {
      systemParts.push(part);
    }
  }
  if (systemParts.length > 0) {
    messages.unshift({ role: 'system', content: systemParts.join('\n\n') });
  }

  const config: ChatConfig = {
    reportPerformance: true,
  };

  // Resolve intra-message prefix breakpoint hints against the final `messages[]`
  // indices (after optional leading `system` unshift). Deduplicate, sort by
  // `(messageIndex, byteOffset)`, cap at `MAX_INPUT_PREFIX_BREAKPOINT_HINTS`
  // (always reserving 1 slot first for the final leading-user multi-block split
  // — where the large static `<system-reminder>` | query boundary sits — before
  // filling the remaining slots with earlier leading-user splits and regular
  // `cache_control` hints), and leave `config.prefixBreakpointHints` unset when
  // empty so plain requests remain shape-identical.
  const systemOffset = systemParts.length > 0 ? 1 : 0;
  const lastMessageIndex = messages.length - 1;
  const candidateHints: { messageIndex: number; byteOffset: number; priority: boolean }[] = [];
  if (systemOffset === 1 && systemCacheControlOffsets.length > 0) {
    const totalSystemBytes = Buffer.byteLength(messages[0]!.content, 'utf8');
    for (const byteOffset of systemCacheControlOffsets) {
      if (byteOffset > 0 && byteOffset < totalSystemBytes) {
        candidateHints.push({ messageIndex: 0, byteOffset, priority: false });
      }
    }
  }
  for (const hint of pendingHints) {
    const messageIndex = hint.preUnshiftIndex + systemOffset;
    if (!hint.atMessageEnd || messageIndex < lastMessageIndex) {
      candidateHints.push({
        messageIndex,
        byteOffset: hint.byteOffset,
        priority: hint.leadingUserSplit === true,
      });
    }
  }
  if (candidateHints.length > 0) {
    candidateHints.sort((a, b) => a.messageIndex - b.messageIndex || a.byteOffset - b.byteOffset);
    const deduped: { messageIndex: number; byteOffset: number; priority: boolean }[] = [];
    for (const hint of candidateHints) {
      const prev = deduped[deduped.length - 1];
      if (prev && prev.messageIndex === hint.messageIndex && prev.byteOffset === hint.byteOffset) {
        prev.priority = prev.priority || hint.priority;
        continue;
      }
      deduped.push({ ...hint });
    }
    let selected: { messageIndex: number; byteOffset: number; priority: boolean }[];
    if (deduped.length <= MAX_INPUT_PREFIX_BREAKPOINT_HINTS) {
      selected = deduped;
    } else {
      const prioritizedAll = deduped.filter((h) => h.priority);
      const prioritized =
        prioritizedAll.length > MAX_INPUT_PREFIX_BREAKPOINT_HINTS
          ? [
              ...prioritizedAll.slice(0, MAX_INPUT_PREFIX_BREAKPOINT_HINTS - 1),
              prioritizedAll[prioritizedAll.length - 1]!,
            ]
          : prioritizedAll;
      const remainingSlots = MAX_INPUT_PREFIX_BREAKPOINT_HINTS - prioritized.length;
      const regular = deduped.filter((h) => !h.priority).slice(0, remainingSlots);
      selected = [...prioritized, ...regular].sort(
        (a, b) => a.messageIndex - b.messageIndex || a.byteOffset - b.byteOffset,
      );
    }
    if (selected.length > 0) {
      // Only the final leading-user multi-block split (where the large static
      // `<system-reminder>` | query boundary sits) carries `priority: true`
      // into the native breakpoint merger so earlier system `cache_control`
      // markers or earlier short leading-user splits cannot crowd it out.
      let finalLeadingUserSplitIdx = -1;
      for (let i = selected.length - 1; i >= 0; i--) {
        if (selected[i]!.priority) {
          finalLeadingUserSplitIdx = i;
          break;
        }
      }
      const hints: PrefixBreakpointHint[] = selected.map(({ messageIndex, byteOffset }, idx) =>
        idx === finalLeadingUserSplitIdx ? { messageIndex, byteOffset, priority: true } : { messageIndex, byteOffset },
      );
      config.prefixBreakpointHints = hints;
    }
  }

  const effort = req.extra_body?.reasoning_effort;
  if (effort !== undefined) {
    const normalizedEffort = normalizeReasoningEffort(effort);
    if (normalizedEffort === undefined) {
      throw new Error('Invalid extra_body.reasoning_effort');
    }
    const level = levelsFamily === undefined ? null : thinkingFor(levelsFamily, normalizedEffort, checkpointEfforts);
    if (level === null) {
      config.reasoningEffort = normalizedEffort;
    } else {
      if (level.reasoningEffort !== undefined) config.reasoningEffort = level.reasoningEffort;
      if (level.thinkingTokenBudget !== undefined) config.thinkingTokenBudget = level.thinkingTokenBudget;
    }
  }
  applyAnthropicThinking(config, req.thinking);
  const thinkingBudget = req.extra_body?.thinking_budget;
  if (thinkingBudget !== undefined) {
    if (!Number.isSafeInteger(thinkingBudget) || thinkingBudget < 0 || thinkingBudget > 2_147_483_647) {
      throw new Error('Invalid extra_body.thinking_budget');
    }
    config.thinkingTokenBudget = thinkingBudget;
  }

  if (req.cache_salt != null) {
    validateCacheSalt(req.cache_salt);
    config.cacheSalt = req.cache_salt;
  }
  if (req.max_tokens != null) {
    config.maxNewTokens = req.max_tokens;
  }
  if (req.temperature != null) {
    config.temperature = req.temperature;
  }
  if (req.top_p != null) {
    config.topP = req.top_p;
  }
  if (req.top_k != null) {
    config.topK = req.top_k;
  }

  const stopSequences = validatedStopSequences(req.stop_sequences);

  if (req.tools && req.tools.length > 0) {
    const toolChoice = req.tool_choice;
    if (toolChoice?.type === 'tool') {
      // `{type:'tool', name:'X'}` is a HARD constraint: the model MUST call X
      // and only X. If the caller omitted the name, or named a tool that is
      // not in `req.tools`, falling through to the all-tools path would
      // silently violate that contract. Reject up front so the failure mode
      // is loud and the client gets a clear 400.
      if (!toolChoice.name) {
        throw new Error('tool_choice.type is "tool" but no name was provided');
      }
      const matched = req.tools.filter((t) => t.name === toolChoice.name);
      if (matched.length === 0) {
        throw new Error(
          `tool_choice references tool "${toolChoice.name}" which is not present in the request's tools list`,
        );
      }
      config.tools = matched.map(mapTool);
      disableThinkingForForcedToolCall(config);
    } else {
      // `tool_choice` is undefined, `auto`, `any` or `none`: the prompt gets
      // the full tools array (`none` too, as in vLLM, whose response then
      // drops the calls). `any` still forces a call.
      config.tools = req.tools.map(mapTool);
      if (toolChoice?.type === 'any') {
        disableThinkingForForcedToolCall(config);
      }
    }
  }

  applyExtraBodyMtpOverrides(config, req.extra_body);

  return { messages, config, stopSequences };
}

/**
 * Validate and apply Anthropic `thinking` (`type`, `budget_tokens`, `display`).
 *
 * - `type: 'enabled'` requires integer `budget_tokens >= 1024`.
 * - `type: 'disabled'` sets `reasoningEffort = 'none'` (when not explicitly set
 *   via `extra_body.reasoning_effort`) and `includeReasoning = false`, keeping
 *   `thinkingTokenBudget = undefined` so `applyServerThinking` leaves it off.
 * - `display` (`'summarized' | 'omitted' | 'updates' | null`) is rejected when
 *   `type === 'disabled'`; `'omitted'` and `'updates'` hide reasoning from
 *   client output (`includeReasoning = false`) while still allowing internal
 *   thought capture for replay.
 */
function applyAnthropicThinking(config: ChatConfig, thinking: unknown): void {
  if (thinking == null) return;
  if (typeof thinking !== 'object' || Array.isArray(thinking)) {
    throw new Error('thinking must be an object');
  }
  const t = thinking as { type?: unknown; budget_tokens?: unknown; display?: unknown };
  if (t.type !== 'enabled' && t.type !== 'disabled' && t.type !== 'adaptive') {
    throw new Error('thinking.type must be enabled, disabled, or adaptive');
  }
  if (t.display !== undefined && t.display !== null) {
    if (t.type === 'disabled') {
      throw new Error('thinking.display requires enabled or adaptive thinking');
    }
    if (t.display !== 'summarized' && t.display !== 'omitted' && t.display !== 'updates') {
      throw new Error('thinking.display must be summarized, omitted, updates, or null');
    }
  }
  if (t.type === 'disabled') {
    if (config.reasoningEffort === undefined) {
      config.reasoningEffort = 'none';
    }
    config.includeReasoning = false;
    return;
  }
  if (t.type === 'enabled') {
    const budget = t.budget_tokens;
    if (typeof budget !== 'number' || !Number.isInteger(budget) || budget < 1024) {
      throw new Error('thinking.budget_tokens must be an integer of at least 1024');
    }
    // Native `thinking_token_budget` is i32; a budget past `max_tokens` caps nothing.
    config.thinkingTokenBudget = Math.min(budget, 2_147_483_647);
  }
  if (t.display === 'omitted' || t.display === 'updates') {
    config.includeReasoning = false;
  }
}

/**
 * Messages `stop_sequences` within Splash's limits on stops (`_stop_sequences`,
 * `Frontend._generation_options`), checked in Splash's order.
 */
function validatedStopSequences(stops: unknown): string[] {
  if (stops == null) return [];
  if (!Array.isArray(stops) || !stops.every((stop) => typeof stop === 'string')) {
    throw new Error('stop_sequences must be an array of strings');
  }
  const strings = stops as string[];
  if (!strings.every((stop) => stop.trim().length > 0)) {
    throw new Error('each of stop_sequences must contain non-whitespace');
  }
  if (strings.length > MAX_STOP_SEQUENCES) {
    throw new Error('stop_sequences must be up to four strings');
  }
  if (strings.some((stop) => codePointCount(stop) > MAX_STOP_SEQUENCE_CHARACTERS)) {
    throw new Error(`each of stop_sequences must be at most ${MAX_STOP_SEQUENCE_CHARACTERS} characters`);
  }
  return strings.slice();
}

function codePointCount(text: string): number {
  let count = 0;
  for (let index = 0; index < text.length; index++) {
    const unit = text.charCodeAt(index);
    if (unit >= 0xd800 && unit <= 0xdbff && index + 1 < text.length) {
      const next = text.charCodeAt(index + 1);
      if (next >= 0xdc00 && next <= 0xdfff) index++;
    }
    count++;
  }
  return count;
}
