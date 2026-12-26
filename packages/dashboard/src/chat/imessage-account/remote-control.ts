/**
 * Self-chat and explicit-allowlist remote control engine for macOS iMessage.
 *
 * Guardrails enforced unconditionally:
 * 1. Watermark (`armedAfterRowId`): enabling remote control never replays historical trigger messages.
 * 2. Strict allowlist (`isAuthorizedMessage`): group chats are always rejected; `self-only` permits only
 *    `config.selfChatGuid`; `allowlist` permits `selfChatGuid` or 1:1 chats matching `config.allowedHandles`.
 * 3. Trigger prefix (`stripTriggerPrefix`): case-insensitive prefix followed by whitespace, never mid-word.
 * 4. Echo-loop prevention (`EchoLedger`): outbound reply chunks are hashed and recorded BEFORE `sendReply`, and stay
 *    active for their TTL so both `is_from_me = 1` and `is_from_me = 0` Self-chat loopback rows are suppressed.
 * 5. Burst coalescing: rapid consecutive prompts in the same chat merge with `\n` over the clamped debounce window.
 * 6. Mid-turn interruption: a new authorized trigger during an active turn aborts its `AbortSignal` and schedules a
 *    fresh coalesced turn once the cancelled turn settles, never dropping follow-ups or overlapping turns.
 */

import { createHash } from 'node:crypto';

import { canonicalHandlesEqual, normalizeEchoText } from './normalize.js';
import { cleanOutboundText } from './sender.js';
import { clampDebounceMs, sanitizeTriggerPrefix } from './settings.js';
import type {
  IMessageChatSummary,
  IMessageMirroredMessage,
  IMessageRemoteControlConfig,
  IMessageRemoteControlTarget,
} from './types.js';

export { cleanOutboundText } from './sender.js';

export const ECHO_TTL_MS = 180_000;
export const ECHO_ENTRIES_MAX = 256;
export const SEEN_GUIDS_MAX = 1_024;
export const DEFAULT_REPLY_CHUNK_CHARS = 3_500;
export const REMOTE_ARM_CLOCK_SKEW_MS = 60_000;
const ECHO_ESCAPE_PREFIX = '[Portato] ';
const ALT_ECHO_ESCAPE_PREFIX = 'Reply: ';

interface EchoEntry {
  chatGuid: string;
  hash: string;
  at: number;
}

export interface EchoLedgerOptions {
  ttlMs?: number;
  maxEntries?: number;
  maxSeenGuids?: number;
}

function sha256Hex(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

function isWhitespaceCode(code: number): boolean {
  return (
    code === 32 ||
    code === 9 ||
    code === 10 ||
    code === 11 ||
    code === 12 ||
    code === 13 ||
    code === 0xa0 ||
    code === 0x2028 ||
    code === 0x2029 ||
    code === 0x3000
  );
}

/**
 * Tracks recently sent agent replies (by `(chatGuid, sha256(normalizeEchoText(text)))` with TTL) and processed
 * `messageGuid`s (bounded LRU) to guarantee zero echo loops — including Self-chat where a single outbound message
 * materializes as both `is_from_me = 1` and `is_from_me = 0` rows in `chat.db`.
 */
export class EchoLedger {
  private readonly ttlMs: number;
  private readonly maxEntries: number;
  private readonly maxSeenGuids: number;
  private readonly sent: EchoEntry[] = [];
  private readonly seenGuids = new Set<string>();

  constructor(options: EchoLedgerOptions = {}) {
    this.ttlMs = options.ttlMs ?? ECHO_TTL_MS;
    this.maxEntries = options.maxEntries ?? ECHO_ENTRIES_MAX;
    this.maxSeenGuids = options.maxSeenGuids ?? SEEN_GUIDS_MAX;
  }

  private prune(now: number): void {
    let keep = 0;
    for (let i = 0; i < this.sent.length; i++) {
      const entry = this.sent[i]!;
      if (now - entry.at <= this.ttlMs) {
        this.sent[keep] = entry;
        keep += 1;
      }
    }
    this.sent.length = keep;
  }

  /** Records an outbound reply chunk BEFORE delivery so WAL flushes during `osascript` are already suppressed. */
  recordSent(chatGuid: string, text: string, now: number = Date.now()): void {
    this.prune(now);
    const hash = sha256Hex(normalizeEchoText(cleanOutboundText(text)));
    for (let i = this.sent.length - 1; i >= 0; i--) {
      const entry = this.sent[i]!;
      if (entry.chatGuid === chatGuid && entry.hash === hash) {
        this.sent.splice(i, 1);
      }
    }
    while (this.sent.length >= this.maxEntries) {
      this.sent.shift();
    }
    this.sent.push({ chatGuid, hash, at: now });
  }

  /**
   * True when `messageGuid` was already processed OR `(chatGuid, normalizeEchoText(text))` matches an unexpired
   * outbound entry. Does NOT consume the outbound entry so both `is_from_me = 1` and `is_from_me = 0` Self-chat
   * loopback rows are suppressed.
   */
  isEcho(chatGuid: string, messageGuid: string, text: string, now: number = Date.now()): boolean {
    if (messageGuid !== '' && this.seenGuids.has(messageGuid)) {
      this.seenGuids.delete(messageGuid);
      this.seenGuids.add(messageGuid);
      return true;
    }
    this.prune(now);
    const hash = sha256Hex(normalizeEchoText(cleanOutboundText(text)));
    for (let i = this.sent.length - 1; i >= 0; i--) {
      const entry = this.sent[i]!;
      if (entry.chatGuid === chatGuid && entry.hash === hash) return true;
    }
    return false;
  }

  /** Marks `messageGuid` as processed in the bounded LRU (max {@link SEEN_GUIDS_MAX}). */
  markSeen(messageGuid: string): void {
    if (messageGuid === '') return;
    this.seenGuids.delete(messageGuid);
    this.seenGuids.add(messageGuid);
    while (this.seenGuids.size > this.maxSeenGuids) {
      const oldest = this.seenGuids.values().next().value;
      if (oldest === undefined) break;
      this.seenGuids.delete(oldest);
    }
  }
}

/**
 * Case-insensitive match of `prefix` at the start of cleaned, trimmed `text`, requiring whitespace right after
 * `prefix` (so `/ai` matches `/ai hello` and `/ai\nhello`, never `/airplanes`). Returns the trimmed prompt body, or
 * `null` when unmatched or empty.
 */
export function stripTriggerPrefix(text: string, prefix: string): string | null {
  const cleanPrefix = cleanOutboundText(prefix).trim();
  if (cleanPrefix === '') return null;
  const trimmed = cleanOutboundText(text).trim();
  if (trimmed.length <= cleanPrefix.length) return null;
  if (trimmed.slice(0, cleanPrefix.length).toLowerCase() !== cleanPrefix.toLowerCase()) return null;
  if (!isWhitespaceCode(trimmed.charCodeAt(cleanPrefix.length))) return null;
  const body = trimmed.slice(cleanPrefix.length).trim();
  return body === '' ? null : body;
}

function findLastWhitespace(text: string, minIndex: number, maxIndex: number): number {
  const start = Math.min(maxIndex, text.length - 1);
  for (let i = start; i >= minIndex; i--) {
    if (isWhitespaceCode(text.charCodeAt(i))) return i;
  }
  return -1;
}

/** Splits long replies cleanly on paragraph, line, or word boundaries without splitting UTF-16 surrogate pairs. */
export function splitReplyChunks(text: string, maxChars: number = DEFAULT_REPLY_CHUNK_CHARS): string[] {
  const limit = Math.max(1, Math.trunc(maxChars));
  let remaining = text.trim();
  if (remaining === '') return [];
  if (remaining.length <= limit) return [remaining];

  const minSoft = Math.floor(limit * 0.3);
  const chunks: string[] = [];

  while (remaining.length > limit) {
    let cut = -1;

    // 1. Prefer paragraph / line / word break past 30% of the chunk budget so bubbles stay balanced.
    const paraSoft = remaining.lastIndexOf('\n\n', limit);
    if (paraSoft >= minSoft && paraSoft > 0) cut = paraSoft;

    if (cut === -1) {
      const lineSoft = remaining.lastIndexOf('\n', limit);
      if (lineSoft >= minSoft && lineSoft > 0) cut = lineSoft;
    }

    if (cut === -1) {
      const wordSoft = findLastWhitespace(remaining, Math.max(1, minSoft), limit);
      if (wordSoft > 0) cut = wordSoft;
    }

    // 2. Fallback to any paragraph / line / word break before doing a hard cut.
    if (cut === -1) {
      const paraAny = remaining.lastIndexOf('\n\n', limit);
      if (paraAny > 0) cut = paraAny;
    }
    if (cut === -1) {
      const lineAny = remaining.lastIndexOf('\n', limit);
      if (lineAny > 0) cut = lineAny;
    }
    if (cut === -1) {
      const wordAny = findLastWhitespace(remaining, 1, limit);
      if (wordAny > 0) cut = wordAny;
    }

    // 3. Hard cut without splitting a UTF-16 surrogate pair.
    if (cut <= 0) {
      cut = limit;
      if (cut > 1 && cut < remaining.length) {
        const high = remaining.charCodeAt(cut - 1);
        const low = remaining.charCodeAt(cut);
        if (high >= 0xd800 && high <= 0xdbff && low >= 0xdc00 && low <= 0xdfff) {
          cut -= 1;
        }
      }
    }

    const piece = remaining.slice(0, cut).trimEnd();
    if (piece !== '') chunks.push(piece);
    remaining = remaining.slice(cut).trimStart();
  }

  if (remaining !== '') chunks.push(remaining);
  return chunks;
}

/**
 * Ensures an outbound remote-control reply chunk is cleaned of NULs/`U+FFFC` and mathematically ineligible as a
 * trigger even if `chat.db` syncs it back hours later after `EchoLedger`'s TTL expires or across an app restart.
 */
export function sanitizeReplyChunk(chunk: string, triggerPrefix: string): string {
  const cleaned = cleanOutboundText(chunk);
  const cleanPrefix = cleanOutboundText(sanitizeTriggerPrefix(triggerPrefix));
  const trimmed = cleaned.trimStart();
  const lowerPrefix = cleanPrefix.toLowerCase();
  const startsWithPrefix =
    cleanPrefix !== '' &&
    trimmed.length >= cleanPrefix.length &&
    trimmed.slice(0, cleanPrefix.length).toLowerCase() === lowerPrefix;
  if (stripTriggerPrefix(cleaned, cleanPrefix) !== null || startsWithPrefix) {
    const escape =
      lowerPrefix.startsWith('[portato]') || ECHO_ESCAPE_PREFIX.toLowerCase().startsWith(lowerPrefix)
        ? ALT_ECHO_ESCAPE_PREFIX
        : ECHO_ESCAPE_PREFIX;
    return `${escape}${cleaned}`;
  }
  return cleaned;
}

function matchesAnyHandle(candidate: string, allowedHandles: readonly string[]): boolean {
  if (candidate.trim() === '' || allowedHandles.length === 0) return false;
  for (const allowed of allowedHandles) {
    if (canonicalHandlesEqual(candidate, allowed)) return true;
  }
  return false;
}

/** True only when `chat` is a verified 1:1 Self-chat matching `config.selfChatGuid`. */
export function isVerifiedSelfChat(chat: IMessageChatSummary | null, config: IMessageRemoteControlConfig): boolean {
  return (
    chat !== null &&
    !chat.isGroup &&
    chat.isSelfChat &&
    config.selfChatGuid !== null &&
    config.selfChatGuid !== '' &&
    chat.guid === config.selfChatGuid
  );
}

/** Evaluates whether `chatGuid` is currently authorized under `config` (used for live revocation & reply checks). */
export function isChatAuthorizedByPolicy(
  chatGuid: string,
  chat: IMessageChatSummary | null,
  config: IMessageRemoteControlConfig,
): { authorized: boolean; isSelfChat: boolean } {
  if (!config.enabled || chat === null || chat.isGroup || chat.guid !== chatGuid) {
    return { authorized: false, isSelfChat: false };
  }
  const isSelfChat = isVerifiedSelfChat(chat, config);
  if (config.mode === 'self-only') {
    return { authorized: isSelfChat, isSelfChat };
  }
  if (isSelfChat) {
    return { authorized: true, isSelfChat: true };
  }
  return {
    authorized: matchesAnyHandle(chat.identifier, config.allowedHandles),
    isSelfChat: false,
  };
}

/**
 * Strict inbound allowlist gate for remote control messages.
 * Rejects disabled configs, retracted messages, historical rows (`rowid <= armedAfterRowId`), unknown chats, and all
 * group chats. Uses exact canonical handle equality (never fuzzy `last10` suffix matching).
 */
export function isAuthorizedMessage(
  msg: IMessageMirroredMessage,
  chat: IMessageChatSummary | null,
  config: IMessageRemoteControlConfig,
  armedAfterRowId = 0,
): boolean {
  if (!config.enabled) return false;
  if (msg.isRetracted) return false;
  if (msg.rowid <= armedAfterRowId) return false;
  if (chat === null || chat.isGroup) return false;
  if (chat.guid !== msg.chatGuid) return false;

  const isSelfChat = isVerifiedSelfChat(chat, config);

  if (config.mode === 'self-only') return isSelfChat;
  if (isSelfChat) return true;

  return (
    !msg.isFromMe &&
    matchesAnyHandle(msg.senderHandle, config.allowedHandles) &&
    canonicalHandlesEqual(chat.identifier, msg.senderHandle)
  );
}

export interface RemoteControlSendReplyOptions {
  signal: AbortSignal;
  canFallback: () => boolean;
}

export interface RemoteControlRunner {
  run(input: {
    chatGuid: string;
    prompt: string;
    targetAgent: IMessageRemoteControlTarget;
    isSelfChat: boolean;
    signal: AbortSignal;
  }): Promise<string | null>;
  sendReply(chatGuid: string, text: string, options?: RemoteControlSendReplyOptions): Promise<boolean>;
}

export interface RevalidatedMessage {
  rowid: number;
  guid: string;
  chatGuid: string;
  senderHandle: string;
  isFromMe: boolean;
  text: string;
  isRetracted: boolean;
}

export interface IMessageRemoteControlOptions {
  echoLedger?: EchoLedger;
  maxReplyChars?: number;
  now?: () => number;
  onError?: (chatGuid: string, error: unknown) => void;
  canStillReply?: (chatGuid: string) => boolean;
  revalidateMessage?: (rowid: number) => RevalidatedMessage | null;
}

interface PendingTrigger {
  rowid: number;
  guid: string;
  text: string;
}

interface ChatLane {
  pending: PendingTrigger[];
  targetAgent: IMessageRemoteControlTarget;
  isSelfChat: boolean;
  triggerPrefix: string;
  debounceTimer: ReturnType<typeof setTimeout> | null;
  activeAbort: AbortController | null;
  activeTurn: Promise<void> | null;
  startAfterSettle: boolean;
}

export class IMessageRemoteControl {
  readonly echoLedger: EchoLedger;
  private readonly runner: RemoteControlRunner;
  private readonly maxReplyChars: number;
  private readonly now: () => number;
  private readonly onError?: (chatGuid: string, error: unknown) => void;
  private readonly canStillReply?: (chatGuid: string) => boolean;
  private readonly revalidateMessage?: (rowid: number) => RevalidatedMessage | null;
  private policy: {
    getChat: (guid: string) => IMessageChatSummary | null;
    config: IMessageRemoteControlConfig;
  } | null = null;
  private armedAfterRowId: number | null = null;
  private armedAtMs = 0;
  private readonly lanes = new Map<string, ChatLane>();
  private closed = false;
  private closing: Promise<void> | null = null;

  constructor(runner: RemoteControlRunner, options: IMessageRemoteControlOptions = {}) {
    this.runner = runner;
    this.echoLedger = options.echoLedger ?? new EchoLedger();
    this.maxReplyChars = options.maxReplyChars ?? DEFAULT_REPLY_CHUNK_CHARS;
    this.now = options.now ?? (() => Date.now());
    this.onError = options.onError;
    this.canStillReply = options.canStillReply;
    this.revalidateMessage = options.revalidateMessage;
  }

  /** Current watermark (`null` while disarmed or closed). */
  get watermark(): number | null {
    return this.armedAfterRowId;
  }

  /** True when armed and not closed. */
  get armed(): boolean {
    return !this.closed && this.armedAfterRowId !== null;
  }

  /** Arms remote control strictly after `lastRowId` and `armedAtMs` so historical messages are never replayed. */
  arm(lastRowId: number, armedAtMs?: number): void {
    if (this.closed) return;
    const normalized = Number.isFinite(lastRowId) ? Math.max(0, Math.trunc(lastRowId)) : 0;
    const armedAt = armedAtMs !== undefined && Number.isFinite(armedAtMs) ? armedAtMs : this.now();
    this.armedAfterRowId = normalized;
    this.armedAtMs = Math.max(0, Math.trunc(armedAt));
  }

  /** Disarms remote control, cancels pending debounces, and aborts all active turns. */
  disarm(): void {
    this.armedAfterRowId = null;
    this.armedAtMs = 0;
    for (const [chatGuid, lane] of this.lanes) {
      this.clearDebounce(lane);
      lane.pending.length = 0;
      lane.startAfterSettle = false;
      if (lane.activeAbort !== null) {
        lane.activeAbort.abort();
      } else {
        this.lanes.delete(chatGuid);
      }
    }
  }

  /**
   * Reconciles all active/pending chat lanes against an updated remote-control policy.
   * Any lane that is no longer authorized immediately has its debounce timer and queued prompts cleared and its
   * in-flight `AbortController` aborted.
   */
  reconcilePolicy(getChat: (guid: string) => IMessageChatSummary | null, config: IMessageRemoteControlConfig): void {
    this.policy = { getChat, config };
    if (!config.enabled) {
      this.disarm();
      return;
    }
    const triggerPrefix = sanitizeTriggerPrefix(config.triggerPrefix);
    for (const [chatGuid, lane] of this.lanes) {
      const check = isChatAuthorizedByPolicy(chatGuid, getChat(chatGuid), config);
      if (!check.authorized) {
        this.clearDebounce(lane);
        lane.pending.length = 0;
        lane.startAfterSettle = false;
        if (lane.activeAbort !== null) {
          lane.activeAbort.abort();
        } else {
          this.lanes.delete(chatGuid);
        }
      } else {
        lane.isSelfChat = check.isSelfChat;
        lane.triggerPrefix = triggerPrefix;
        lane.targetAgent = check.isSelfChat ? config.targetAgent : 'chat';
      }
    }
  }

  /** Permanently closes remote control, aborting active turns and waiting for them to settle. */
  close(): Promise<void> {
    if (this.closing !== null) return this.closing;
    this.closed = true;
    this.policy = null;
    this.disarm();
    const pending: Promise<void>[] = [];
    for (const lane of this.lanes.values()) {
      if (lane.activeTurn !== null) pending.push(lane.activeTurn);
    }
    this.closing = (async () => {
      if (pending.length > 0) await Promise.allSettled(pending);
      this.lanes.clear();
    })();
    return this.closing;
  }

  /** Chat GUIDs that currently have a pending debounced prompt or an in-flight turn. */
  activeChats(): string[] {
    const out: string[] = [];
    for (const [chatGuid, lane] of this.lanes) {
      if (lane.activeTurn !== null || lane.debounceTimer !== null || lane.pending.length > 0) {
        out.push(chatGuid);
      }
    }
    return out;
  }

  /** Processes newly observed mirrored messages against the watermark, echo ledger, allowlist, and trigger prefix. */
  ingest(
    messages: readonly IMessageMirroredMessage[],
    getChat: (guid: string) => IMessageChatSummary | null,
    config: IMessageRemoteControlConfig,
  ): void {
    if (this.closed || this.armedAfterRowId === null || !config.enabled || messages.length === 0) return;

    this.policy = { getChat, config };
    const ordered = messages.length <= 1 ? messages : [...messages].sort((a, b) => a.rowid - b.rowid);
    const prefix = sanitizeTriggerPrefix(config.triggerPrefix);
    const debounceMs = clampDebounceMs(config.debounceMs);
    const now = this.now();
    const minDateMs = this.armedAtMs - REMOTE_ARM_CLOCK_SKEW_MS;

    for (const msg of ordered) {
      if (this.echoLedger.isEcho(msg.chatGuid, msg.guid, msg.text, now)) {
        this.echoLedger.markSeen(msg.guid);
        continue;
      }
      if (!Number.isFinite(msg.dateMs) || msg.dateMs <= 0 || msg.dateMs < minDateMs) continue;

      const chat = getChat(msg.chatGuid);
      if (!isAuthorizedMessage(msg, chat, config, this.armedAfterRowId)) continue;

      const body = stripTriggerPrefix(msg.text, prefix);
      if (body === null) continue;

      const isSelfChat = isVerifiedSelfChat(chat, config);
      const effectiveTarget: IMessageRemoteControlTarget = isSelfChat ? config.targetAgent : 'chat';

      this.echoLedger.markSeen(msg.guid);
      this.enqueue(
        msg.chatGuid,
        { rowid: msg.rowid, guid: msg.guid, text: body },
        effectiveTarget,
        isSelfChat,
        prefix,
        debounceMs,
      );
    }
  }

  private clearDebounce(lane: ChatLane): void {
    if (lane.debounceTimer !== null) {
      clearTimeout(lane.debounceTimer);
      lane.debounceTimer = null;
    }
  }

  private checkLivePolicy(
    chatGuid: string,
    lane: ChatLane,
  ): { allowed: boolean; isSelfChat: boolean; triggerPrefix: string; targetAgent: IMessageRemoteControlTarget } {
    if (this.closed || this.armedAfterRowId === null) {
      return { allowed: false, isSelfChat: false, triggerPrefix: lane.triggerPrefix, targetAgent: 'chat' };
    }
    if (this.canStillReply !== undefined && !this.canStillReply(chatGuid)) {
      return { allowed: false, isSelfChat: false, triggerPrefix: lane.triggerPrefix, targetAgent: 'chat' };
    }
    if (this.policy !== null) {
      const check = isChatAuthorizedByPolicy(chatGuid, this.policy.getChat(chatGuid), this.policy.config);
      if (!check.authorized) {
        return { allowed: false, isSelfChat: false, triggerPrefix: lane.triggerPrefix, targetAgent: 'chat' };
      }
      return {
        allowed: true,
        isSelfChat: check.isSelfChat,
        triggerPrefix: sanitizeTriggerPrefix(this.policy.config.triggerPrefix),
        targetAgent: check.isSelfChat ? this.policy.config.targetAgent : 'chat',
      };
    }
    return {
      allowed: true,
      isSelfChat: lane.isSelfChat,
      triggerPrefix: lane.triggerPrefix,
      targetAgent: lane.isSelfChat ? lane.targetAgent : 'chat',
    };
  }

  private enqueue(
    chatGuid: string,
    trigger: PendingTrigger,
    targetAgent: IMessageRemoteControlTarget,
    isSelfChat: boolean,
    triggerPrefix: string,
    debounceMs: number,
  ): void {
    let lane = this.lanes.get(chatGuid);
    if (lane === undefined) {
      lane = {
        pending: [],
        targetAgent,
        isSelfChat,
        triggerPrefix,
        debounceTimer: null,
        activeAbort: null,
        activeTurn: null,
        startAfterSettle: false,
      };
      this.lanes.set(chatGuid, lane);
    }

    lane.pending.push(trigger);
    lane.targetAgent = targetAgent;
    lane.isSelfChat = isSelfChat;
    lane.triggerPrefix = triggerPrefix;
    lane.startAfterSettle = false;

    // Mid-turn interruption: immediately abort any in-flight turn for this chat.
    if (lane.activeAbort !== null && !lane.activeAbort.signal.aborted) {
      lane.activeAbort.abort();
    }

    this.clearDebounce(lane);
    lane.debounceTimer = setTimeout(() => {
      lane.debounceTimer = null;
      if (this.closed || this.armedAfterRowId === null || lane.pending.length === 0) {
        if (lane.activeTurn === null) this.lanes.delete(chatGuid);
        return;
      }
      if (lane.activeTurn !== null) {
        lane.startAfterSettle = true;
        return;
      }
      this.startTurn(chatGuid, lane);
    }, debounceMs);
  }

  /**
   * Re-checks each pending trigger against the live source row before dispatch so messages retracted, deleted, or
   * edited away from the trigger prefix during the debounce window are dropped and edited prompts use current text.
   */
  private revalidateBatch(
    chatGuid: string,
    batch: readonly PendingTrigger[],
    triggerPrefix: string,
  ): { prompts: string[]; activeTriggers: PendingTrigger[] } {
    if (this.revalidateMessage === undefined) {
      return {
        prompts: batch.map((item) => item.text),
        activeTriggers: [...batch],
      };
    }
    const prompts: string[] = [];
    const activeTriggers: PendingTrigger[] = [];
    for (const item of batch) {
      let current: RevalidatedMessage | null;
      try {
        current = this.revalidateMessage(item.rowid);
      } catch {
        continue;
      }
      if (current === null || current.isRetracted) continue;
      if (current.chatGuid !== chatGuid) continue;
      if (item.guid !== '' && current.guid !== item.guid) continue;
      const body = stripTriggerPrefix(current.text, triggerPrefix);
      if (body === null) continue;
      prompts.push(body);
      activeTriggers.push(item);
    }
    return { prompts, activeTriggers };
  }

  /**
   * Revalidates right before reply delivery that at least one triggering rowid is still present, non-retracted, and
   * still carries the trigger prefix in live `chat.db`.
   */
  private hasLiveTrigger(
    chatGuid: string,
    triggers: readonly PendingTrigger[],
    rowids: readonly number[],
    triggerPrefix: string,
  ): boolean {
    if (this.revalidateMessage === undefined) return true;
    if (rowids.length === 0) return false;
    const guidByRowId = new Map<number, string>();
    for (const item of triggers) guidByRowId.set(item.rowid, item.guid);
    for (const rowid of rowids) {
      let current: RevalidatedMessage | null;
      try {
        current = this.revalidateMessage(rowid);
      } catch {
        continue;
      }
      if (current === null || current.isRetracted) continue;
      if (current.chatGuid !== chatGuid) continue;
      const expectedGuid = guidByRowId.get(rowid) ?? '';
      if (expectedGuid !== '' && current.guid !== expectedGuid) continue;
      if (stripTriggerPrefix(current.text, triggerPrefix) !== null) return true;
    }
    return false;
  }

  private startTurn(chatGuid: string, lane: ChatLane): void {
    const liveBeforeRun = this.checkLivePolicy(chatGuid, lane);
    if (!liveBeforeRun.allowed) {
      lane.pending.length = 0;
      lane.startAfterSettle = false;
      if (lane.activeTurn === null && lane.debounceTimer === null) {
        this.lanes.delete(chatGuid);
      }
      return;
    }

    const batch = lane.pending.splice(0);
    const { prompts, activeTriggers } = this.revalidateBatch(chatGuid, batch, liveBeforeRun.triggerPrefix);
    const triggerRowIds: readonly number[] = activeTriggers.map((item) => item.rowid);
    if (prompts.length === 0 || triggerRowIds.length === 0) {
      lane.startAfterSettle = false;
      if (lane.activeTurn === null && lane.debounceTimer === null) {
        this.lanes.delete(chatGuid);
      }
      return;
    }

    const prompt = prompts.join('\n');
    const isSelfChat = liveBeforeRun.isSelfChat;
    const targetAgent = isSelfChat ? liveBeforeRun.targetAgent : 'chat';
    const abort = new AbortController();
    lane.activeAbort = abort;
    let settled = false;

    const turn = (async (): Promise<void> => {
      try {
        if (abort.signal.aborted || !this.checkLivePolicy(chatGuid, lane).allowed) return;
        const reply = await this.runner.run({
          chatGuid,
          prompt,
          targetAgent,
          isSelfChat,
          signal: abort.signal,
        });
        if (reply === null || abort.signal.aborted || this.closed || this.armedAfterRowId === null) return;
        const liveBeforeReply = this.checkLivePolicy(chatGuid, lane);
        if (!liveBeforeReply.allowed) return;
        if (!this.hasLiveTrigger(chatGuid, activeTriggers, triggerRowIds, liveBeforeReply.triggerPrefix)) return;
        const cleanedReply = cleanOutboundText(reply);
        const chunks = splitReplyChunks(cleanedReply, this.maxReplyChars);
        for (const rawChunk of chunks) {
          if (abort.signal.aborted || this.closed || this.armedAfterRowId === null) break;
          const liveForChunk = this.checkLivePolicy(chatGuid, lane);
          if (!liveForChunk.allowed) break;
          if (!this.hasLiveTrigger(chatGuid, activeTriggers, triggerRowIds, liveForChunk.triggerPrefix)) break;
          const cleanedChunk = cleanOutboundText(rawChunk);
          if (cleanedChunk.trim() === '') continue;
          const safeChunk = sanitizeReplyChunk(cleanedChunk, liveForChunk.triggerPrefix);
          // Record in EchoLedger BEFORE sending so WAL flush during AppleScript is always suppressed.
          this.echoLedger.recordSent(chatGuid, safeChunk, this.now());
          const sent = await this.runner.sendReply(chatGuid, safeChunk, {
            signal: abort.signal,
            canFallback: () => {
              if (abort.signal.aborted) return false;
              const liveForFallback = this.checkLivePolicy(chatGuid, lane);
              return (
                liveForFallback.allowed &&
                this.hasLiveTrigger(chatGuid, activeTriggers, triggerRowIds, liveForFallback.triggerPrefix)
              );
            },
          });
          if (!sent) break;
        }
      } catch (error) {
        if (!abort.signal.aborted) this.onError?.(chatGuid, error);
      } finally {
        settled = true;
        if (lane.activeAbort === abort) {
          lane.activeAbort = null;
          lane.activeTurn = null;
        }
        if (
          !this.closed &&
          this.armedAfterRowId !== null &&
          lane.startAfterSettle &&
          lane.pending.length > 0 &&
          lane.debounceTimer === null &&
          lane.activeTurn === null
        ) {
          lane.startAfterSettle = false;
          this.startTurn(chatGuid, lane);
        } else if (lane.pending.length === 0 && lane.debounceTimer === null && lane.activeTurn === null) {
          this.lanes.delete(chatGuid);
        }
      }
    })();

    if (!settled) lane.activeTurn = turn;
  }
}
