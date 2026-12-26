/**
 * Outbound macOS Messages.app sender using static AppleScript scripts with strictly out-of-band `argv` arguments.
 *
 * Security & reliability invariants:
 * - Zero string interpolation into AppleScript source — all dynamic values pass through `osascript - <argv>`.
 * - Attachments are validated and staged into `~/Pictures/Portato/Outbox/` before calling `osascript` so
 *   sandboxed Messages.app can read them.
 * - Process timeouts / kills / AppleEvent `-1712` return `uncertain: true` so callers keep the draft ledger
 *   in `'unknown'` state and never double-send.
 * - Sliding-window rate limiter caps bursts at 15/min and 120/hour.
 *
 * Zero regular expressions.
 */

import { homedir } from 'node:os';

import { stageOutboundAttachment, type StagedOutboundAttachment } from './media.js';
import { defaultExecFile, type ExecFileError, type ExecFileFn } from './permissions.js';
import { stripAttachmentPlaceholders } from './typedstream.js';

export const DEFAULT_MAX_SENDS_PER_MINUTE = 15;
export const DEFAULT_MAX_SENDS_PER_HOUR = 120;
export const DEFAULT_SEND_TIMEOUT_MS = 25_000;

const ONE_MINUTE_MS = 60_000;
const ONE_HOUR_MS = 3_600_000;

export const SEND_TEXT_BY_GUID_SCRIPT = [
  'on run argv',
  '  set targetGuid to item 1 of argv',
  '  set msgText to item 2 of argv',
  '  tell application "Messages"',
  '    try',
  '      set targetChat to chat id targetGuid',
  '    on error number errNum',
  '      return "MLX_ERR:lookup:" & (errNum as text)',
  '    end try',
  '    try',
  '      send msgText to targetChat',
  '    on error number errNum',
  '      return "MLX_ERR:deliver:" & (errNum as text)',
  '    end try',
  '  end tell',
  '  return "MLX_OK"',
  'end run',
].join('\n');

export const SEND_ATTACH_BY_GUID_SCRIPT = [
  'on run argv',
  '  set targetGuid to item 1 of argv',
  '  set attachPath to item 2 of argv',
  '  tell application "Messages"',
  '    try',
  '      set targetChat to chat id targetGuid',
  '    on error number errNum',
  '      return "MLX_ERR:lookup:" & (errNum as text)',
  '    end try',
  '    try',
  '      send (POSIX file attachPath) to targetChat',
  '    on error number errNum',
  '      return "MLX_ERR:deliver:" & (errNum as text)',
  '    end try',
  '  end tell',
  '  return "MLX_OK"',
  'end run',
].join('\n');

export const SEND_TEXT_BY_PARTICIPANT_SCRIPT = [
  'on run argv',
  '  set targetHandle to item 1 of argv',
  '  set svcName to item 2 of argv',
  '  set msgText to item 3 of argv',
  '  tell application "Messages"',
  '    try',
  '      if svcName is "SMS" then',
  '        set targetService to 1st account whose service type = SMS',
  '      else',
  '        set targetService to 1st account whose service type = iMessage',
  '      end if',
  '      set targetBuddy to participant targetHandle of targetService',
  '    on error number errNum',
  '      return "MLX_ERR:lookup:" & (errNum as text)',
  '    end try',
  '    try',
  '      send msgText to targetBuddy',
  '    on error number errNum',
  '      return "MLX_ERR:deliver:" & (errNum as text)',
  '    end try',
  '  end tell',
  '  return "MLX_OK"',
  'end run',
].join('\n');

export const SEND_ATTACH_BY_PARTICIPANT_SCRIPT = [
  'on run argv',
  '  set targetHandle to item 1 of argv',
  '  set svcName to item 2 of argv',
  '  set attachPath to item 3 of argv',
  '  tell application "Messages"',
  '    try',
  '      if svcName is "SMS" then',
  '        set targetService to 1st account whose service type = SMS',
  '      else',
  '        set targetService to 1st account whose service type = iMessage',
  '      end if',
  '      set targetBuddy to participant targetHandle of targetService',
  '    on error number errNum',
  '      return "MLX_ERR:lookup:" & (errNum as text)',
  '    end try',
  '    try',
  '      send (POSIX file attachPath) to targetBuddy',
  '    on error number errNum',
  '      return "MLX_ERR:deliver:" & (errNum as text)',
  '    end try',
  '  end tell',
  '  return "MLX_OK"',
  'end run',
].join('\n');

export interface OutboundRateLimiterOptions {
  maxPerMinute?: number;
  maxPerHour?: number;
  now?: () => number;
}

interface RateLimitEntry {
  id: number;
  at: number;
}

export class OutboundRateLimiter {
  readonly #maxPerMinute: number;
  readonly #maxPerHour: number;
  readonly #now: () => number;
  #entries: RateLimitEntry[] = [];
  #nextId = 1;

  constructor(options: OutboundRateLimiterOptions = {}) {
    this.#maxPerMinute = Math.max(1, Math.trunc(options.maxPerMinute ?? DEFAULT_MAX_SENDS_PER_MINUTE));
    this.#maxPerHour = Math.max(1, Math.trunc(options.maxPerHour ?? DEFAULT_MAX_SENDS_PER_HOUR));
    this.#now = options.now ?? Date.now;
  }

  canSend(): boolean {
    const now = this.#now();
    this.#prune(now);
    const inMinute = this.#countSince(now - ONE_MINUTE_MS);
    return inMinute < this.#maxPerMinute && this.#entries.length < this.#maxPerHour;
  }

  /**
   * Synchronously reserves one outbound send slot before any `await` or AppleScript invocation.
   * Returns a one-shot `release()` function to call ONLY on definite pre-delivery failure, or `null` when rate-limited.
   */
  tryReserve(): (() => void) | null {
    const now = this.#now();
    this.#prune(now);
    const inMinute = this.#countSince(now - ONE_MINUTE_MS);
    if (inMinute >= this.#maxPerMinute || this.#entries.length >= this.#maxPerHour) {
      return null;
    }
    const id = this.#nextId++;
    this.#entries.push({ id, at: now });
    let released = false;
    return () => {
      if (released) return;
      released = true;
      const idx = this.#entries.findIndex((entry) => entry.id === id);
      if (idx !== -1) {
        this.#entries.splice(idx, 1);
      }
    };
  }

  recordSend(): void {
    const now = this.#now();
    this.#prune(now);
    const id = this.#nextId++;
    this.#entries.push({ id, at: now });
  }

  remainingInMinute(): number {
    const now = this.#now();
    this.#prune(now);
    const inMinute = this.#countSince(now - ONE_MINUTE_MS);
    return Math.max(0, Math.min(this.#maxPerMinute - inMinute, this.#maxPerHour - this.#entries.length));
  }

  #prune(now: number): void {
    const cutoff = now - ONE_HOUR_MS;
    let write = 0;
    for (let read = 0; read < this.#entries.length; read++) {
      const entry = this.#entries[read]!;
      if (entry.at > cutoff) {
        this.#entries[write] = entry;
        write += 1;
      }
    }
    this.#entries.length = write;
  }

  #countSince(cutoff: number): number {
    let count = 0;
    for (let i = 0; i < this.#entries.length; i++) {
      if (this.#entries[i]!.at > cutoff) count += 1;
    }
    return count;
  }
}

export interface IMessageSendRequest {
  chatGuid: string | null;
  handle: string | null;
  service?: 'iMessage' | 'SMS';
  text: string;
  attachmentPath?: string | null;
}

export type IMessageSendFailureReason =
  | 'no-automation'
  | 'not-found'
  | 'bad-target'
  | 'empty-message'
  | 'bad-attachment'
  | 'rate-limited'
  | 'send-failed';

export type IMessageSendResult =
  | { ok: true; stagedPath: string | null }
  | { ok: false; reason: IMessageSendFailureReason; uncertain: boolean };

export interface SendIMessageOptions {
  homeDir?: string;
  outboxManifestPath?: string;
  expectedAttachmentSha256?: string;
  platform?: NodeJS.Platform;
  execFileFn?: ExecFileFn;
  rateLimiter?: OutboundRateLimiter;
  timeoutMs?: number;
  now?: number;
  signal?: AbortSignal;
  canFallback?: () => boolean;
  beforePhase?: (phase: 'text' | 'attachment') => boolean;
}

/**
 * Removes NUL bytes and inline attachment placeholders (`U+FFFC`) so outbound text matches what Messages.app and
 * `chatdb.ts` store and compare.
 */
export function cleanOutboundText(text: string): string {
  return stripAttachmentPlaceholders(text);
}

function shouldSkipNonDarwin(platform: NodeJS.Platform | undefined, execFileFn: ExecFileFn | undefined): boolean {
  if (platform !== undefined) return platform !== 'darwin';
  if (execFileFn !== undefined) return false;
  return process.platform !== 'darwin';
}

type OsascriptPhaseOutcome = { ok: true } | { ok: false; reason: IMessageSendFailureReason; uncertain: boolean };

function parseSignedInt(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === '' || trimmed.length > 12) return null;
  let start = 0;
  let neg = false;
  if (trimmed[0] === '-') {
    neg = true;
    start = 1;
  } else if (trimmed[0] === '+') {
    start = 1;
  }
  if (start >= trimmed.length) return null;
  let value = 0;
  for (let i = start; i < trimmed.length; i++) {
    const c = trimmed.charCodeAt(i);
    if (c < 48 || c > 57) return null;
    value = value * 10 + (c - 48);
  }
  const signed = neg ? -value : value;
  return Number.isSafeInteger(signed) ? signed : null;
}

function hasNoAutomationStderr(stderrLower: string): boolean {
  return (
    stderrLower.includes('(-1743)') ||
    stderrLower.includes('erraeeventnotpermitted') ||
    stderrLower.includes('not authorized to send apple events')
  );
}

function classifyStdoutMarker(stdout: string): OsascriptPhaseOutcome | null {
  const trimmed = stdout.trim();
  if (trimmed === 'MLX_OK') return { ok: true };

  if (trimmed.startsWith('MLX_ERR:lookup:')) {
    const code = parseSignedInt(trimmed.slice('MLX_ERR:lookup:'.length));
    if (code === -1743) return { ok: false, reason: 'no-automation', uncertain: false };
    if (code === -1728) return { ok: false, reason: 'not-found', uncertain: false };
    return { ok: false, reason: 'send-failed', uncertain: false };
  }

  if (trimmed.startsWith('MLX_ERR:deliver:')) {
    const code = parseSignedInt(trimmed.slice('MLX_ERR:deliver:'.length));
    if (code === -1743) return { ok: false, reason: 'no-automation', uncertain: false };
    // Deliver-phase errors (including -1712 timeout) leave delivery uncertain; never retry or fall back.
    return { ok: false, reason: 'send-failed', uncertain: true };
  }

  return null;
}

function classifyOsascriptError(error: unknown): { reason: IMessageSendFailureReason; uncertain: boolean } {
  const err = (error ?? {}) as ExecFileError;

  // FIRST check process kill / signal / timeout before inspecting any streams.
  if (err.killed === true || (typeof err.signal === 'string' && err.signal.length > 0) || err.code === 'ETIMEDOUT') {
    return { reason: 'send-failed', uncertain: true };
  }

  // Structured stdout markers take priority when present.
  if (typeof err.stdout === 'string' && err.stdout.trim() !== '') {
    const marker = classifyStdoutMarker(err.stdout);
    if (marker !== null && !marker.ok) {
      return { reason: marker.reason, uncertain: marker.uncertain };
    }
  }

  // NEVER inspect err.message (Node includes full argv with the user's message body!).
  const stderrLower = typeof err.stderr === 'string' ? err.stderr.toLowerCase() : '';

  if (hasNoAutomationStderr(stderrLower)) {
    return { reason: 'no-automation', uncertain: false };
  }

  if (stderrLower.includes('(-1712)') || stderrLower.includes('erraetimeout') || stderrLower.includes('timed out')) {
    return { reason: 'send-failed', uncertain: true };
  }

  return { reason: 'send-failed', uncertain: false };
}

function inferService(request: IMessageSendRequest): 'iMessage' | 'SMS' {
  if (request.service === 'SMS' || request.service === 'iMessage') return request.service;
  if (request.chatGuid !== null && request.chatGuid.startsWith('SMS;')) return 'SMS';
  return 'iMessage';
}

/**
 * Sends a text and/or staged file attachment via macOS `Messages.app` using static AppleScript + `argv`.
 * Automatically falls back from `chat id` to 1:1 `participant` ONLY when lookup fails before delivery with `-1728`
 * (`MLX_ERR:lookup:-1728`) and a handle exists.
 */
export async function sendIMessage(
  request: IMessageSendRequest,
  options: SendIMessageOptions = {},
): Promise<IMessageSendResult> {
  if (shouldSkipNonDarwin(options.platform, options.execFileFn)) {
    return { ok: false, reason: 'send-failed', uncertain: false };
  }
  if (options.signal?.aborted) {
    return { ok: false, reason: 'send-failed', uncertain: false };
  }

  const chatGuid = request.chatGuid?.trim() || null;
  const handle = request.handle?.trim() || null;
  if (chatGuid === null && handle === null) {
    return { ok: false, reason: 'bad-target', uncertain: false };
  }
  if ((chatGuid !== null && chatGuid.includes('\0')) || (handle !== null && handle.includes('\0'))) {
    return { ok: false, reason: 'bad-target', uncertain: false };
  }

  const text = cleanOutboundText(request.text);
  const rawAttachment = request.attachmentPath?.trim() || null;
  if (text.trim() === '' && rawAttachment === null) {
    return { ok: false, reason: 'empty-message', uncertain: false };
  }

  const releaseRateLimit = options.rateLimiter !== undefined ? options.rateLimiter.tryReserve() : () => {};
  if (releaseRateLimit === null) {
    return { ok: false, reason: 'rate-limited', uncertain: false };
  }

  let keepReservation = false;
  let staged: StagedOutboundAttachment | null = null;
  try {
    if (rawAttachment !== null) {
      try {
        staged = stageOutboundAttachment(
          rawAttachment,
          options.homeDir ?? homedir(),
          options.now,
          options.outboxManifestPath,
          options.expectedAttachmentSha256,
        );
      } catch {
        return { ok: false, reason: 'bad-attachment', uncertain: false };
      }
    }

    const exec = options.execFileFn ?? defaultExecFile;
    const timeout = options.timeoutMs ?? DEFAULT_SEND_TIMEOUT_MS;
    const stagedPath = staged?.stagedPath ?? null;
    const hasText = text.trim() !== '';
    const service = inferService(request);

    const runOsascript = async (script: string, args: readonly string[]): Promise<OsascriptPhaseOutcome> => {
      try {
        const { stdout, stderr } = await exec('/usr/bin/osascript', ['-', ...args], {
          input: script,
          timeout,
        });
        const marker = classifyStdoutMarker(stdout);
        if (marker !== null) return marker;
        const stderrLower = stderr.toLowerCase();
        if (hasNoAutomationStderr(stderrLower)) {
          return { ok: false, reason: 'no-automation', uncertain: false };
        }
        return { ok: false, reason: 'send-failed', uncertain: true };
      } catch (error) {
        return { ok: false, ...classifyOsascriptError(error) };
      }
    };

    const runTextByGuid = (): Promise<OsascriptPhaseOutcome> =>
      runOsascript(SEND_TEXT_BY_GUID_SCRIPT, [chatGuid!, text]);

    const runTextByParticipant = (): Promise<OsascriptPhaseOutcome> =>
      runOsascript(SEND_TEXT_BY_PARTICIPANT_SCRIPT, [handle!, service, text]);

    const runAttachByGuid = (): Promise<OsascriptPhaseOutcome> =>
      runOsascript(SEND_ATTACH_BY_GUID_SCRIPT, [chatGuid!, stagedPath!]);

    const runAttachByParticipant = (): Promise<OsascriptPhaseOutcome> =>
      runOsascript(SEND_ATTACH_BY_PARTICIPANT_SCRIPT, [handle!, service, stagedPath!]);

    const fallbackAllowed = (): boolean => {
      if (options.signal?.aborted) return false;
      if (options.canFallback === undefined) return true;
      try {
        return options.canFallback();
      } catch {
        return false;
      }
    };

    const phaseAllowed = (phase: 'text' | 'attachment'): boolean => {
      if (options.beforePhase === undefined) return true;
      try {
        return options.beforePhase(phase);
      } catch {
        return false;
      }
    };

    const sendPhaseWithFallback = async (
      runGuid: () => Promise<OsascriptPhaseOutcome>,
      runPart: () => Promise<OsascriptPhaseOutcome>,
    ): Promise<
      { ok: true; mode: 'guid' | 'participant' } | { ok: false; reason: IMessageSendFailureReason; uncertain: boolean }
    > => {
      if (chatGuid !== null) {
        const first = await runGuid();
        if (first.ok) return { ok: true, mode: 'guid' };
        // ONLY lookup:-1728 (`not-found` with `uncertain: false`) before delivery triggers 1:1 participant fallback,
        // and NEVER if aborted or revoked while lookup was in flight.
        if (first.reason === 'not-found' && !first.uncertain && handle !== null) {
          if (!fallbackAllowed()) {
            return { ok: false, reason: 'not-found', uncertain: false };
          }
          const second = await runPart();
          if (second.ok) return { ok: true, mode: 'participant' };
          return second;
        }
        return first;
      }
      const direct = await runPart();
      if (direct.ok) return { ok: true, mode: 'participant' };
      return direct;
    };

    // Attachment-only delivery (no text): allow lookup:-1728 guid -> participant fallback before anything is delivered.
    if (!hasText) {
      if (!phaseAllowed('attachment')) {
        staged?.cleanup();
        return { ok: false, reason: 'bad-target', uncertain: false };
      }
      const res = await sendPhaseWithFallback(runAttachByGuid, runAttachByParticipant);
      if (res.ok) {
        keepReservation = true;
        return { ok: true, stagedPath };
      }
      if (res.uncertain) {
        keepReservation = true;
      } else {
        staged?.cleanup();
      }
      return { ok: false, reason: res.reason, uncertain: res.uncertain };
    }

    // Phase 1: deliver text first (attachment was already validated and staged before any send).
    if (!phaseAllowed('text')) {
      staged?.cleanup();
      return { ok: false, reason: 'bad-target', uncertain: false };
    }
    const textRes = await sendPhaseWithFallback(runTextByGuid, runTextByParticipant);
    if (!textRes.ok) {
      if (textRes.uncertain) {
        keepReservation = true;
      } else {
        staged?.cleanup();
      }
      return { ok: false, reason: textRes.reason, uncertain: textRes.uncertain };
    }

    // Text HAS already been delivered (`anyDelivered === true`): always retain rate-limit reservation.
    keepReservation = true;

    // Text-only delivery succeeded.
    if (stagedPath === null) {
      return { ok: true, stagedPath: null };
    }

    if (options.signal?.aborted) {
      staged?.cleanup();
      return { ok: false, reason: 'send-failed', uncertain: true };
    }

    if (!phaseAllowed('attachment')) {
      staged?.cleanup();
      return { ok: false, reason: 'bad-target', uncertain: true };
    }

    // Phase 2: text HAS already been delivered (`anyDelivered === true`).
    // Send attachment using ONLY the exact mode that succeeded for text (never fall back and resend text).
    // Any attachment error here MUST return `uncertain: true` so the draft ledger keeps `'unknown'` ("Not confirmed")
    // and never reopens the whole draft to duplicate the already-delivered text.
    const attachRes = textRes.mode === 'guid' ? await runAttachByGuid() : await runAttachByParticipant();
    if (attachRes.ok) {
      return { ok: true, stagedPath };
    }
    if (!attachRes.uncertain) {
      staged?.cleanup();
    }
    return { ok: false, reason: 'send-failed', uncertain: true };
  } finally {
    if (!keepReservation) releaseRateLimit();
  }
}
