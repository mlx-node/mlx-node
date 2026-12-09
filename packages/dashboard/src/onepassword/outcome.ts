/**
 * How a helper reply maps to what the 1Password row shows. Only three SDK errors are typed
 * (`DesktopSessionExpiredError`, `RateLimitExceededError`, `AuthExpiredError`); every other failure is free text whose
 * wording is not known yet, so the text cases live in one table, {@link SDK_TEXT_STATES}.
 */

import type { OnePasswordConnectReply, OnePasswordOutcome } from './types.js';

/** What a known SDK text means: a Connect outcome, or that the app is gone or too old after all. */
export type SdkTextState =
  | Exclude<OnePasswordOutcome, 'allowed' | 'expired' | 'cancelled'>
  | 'app-not-found'
  | 'app-too-old';

/**
 * Words of the SDK's error messages, matched case-blind anywhere in the message. The first row whose words appear
 * wins; a message no row knows reads as `no-answer` and is shown as it is.
 *
 * Link off is known by its IPC code instead ({@link IPC_CODE_STATES}).
 *
 * TODO(owner live test): the 1Password app's words for a wrong account name, Deny (or the window closed), and locked
 * are not known yet. The owner's live test records the SDK's text for each; add those words to the empty rows below.
 */
export const SDK_TEXT_STATES: ReadonlyArray<{ state: SdkTextState; words: readonly string[] }> = [
  // From the SDK's own source (shared_lib_core.js 0.6.0): no library at any path, and a library without the call.
  { state: 'app-not-found', words: ['1password desktop application not found'] },
  { state: 'app-too-old', words: ['sendmessage function not found on module'] },
  // TODO(owner live test): fill in from the recorded SDK text.
  { state: 'link-off', words: [] },
  { state: 'wrong-name', words: [] },
  { state: 'denied', words: [] },
  { state: 'no-answer', words: [] },
];

/** The prefix of the IPC library's own failures, followed by its numeric code. */
const IPC_FAILURE = 'ipc operation failed:';

/**
 * IPC library codes that mean 1Password has no SDK endpoint: "Integrate with 1Password SDKs" is off, or 1Password is not
 * running. macOS: -3, seen in the owner's test on 2026-12-08 (launchd: failed lookup of
 * `1PASSWORD_SDK_INTEGRATIONS_PORT`, error 3; the setting was off). Linux and Windows: -2, as other SDK users report.
 */
export const IPC_CODE_STATES: ReadonlyMap<number, SdkTextState> = new Map([
  [-3, 'link-off'],
  [-2, 'link-off'],
]);

/** The code after "IPC operation failed:" in an SDK message, or null when there is none. */
export function ipcFailureCode(message: string): number | null {
  const text = message.toLowerCase();
  const at = text.indexOf(IPC_FAILURE);
  if (at < 0) return null;
  let i = at + IPC_FAILURE.length;
  while (text[i] === ' ') i += 1;
  let sign = 1;
  if (text[i] === '-') {
    sign = -1;
    i += 1;
  }
  let digits = '';
  while (i < text.length && text[i] >= '0' && text[i] <= '9') {
    digits += text[i];
    i += 1;
  }
  return digits === '' ? null : sign * Number(digits);
}

/** The table's state for an SDK message, or null when no row knows it. */
export function sdkTextState(message: string): SdkTextState | null {
  const code = ipcFailureCode(message);
  if (code !== null) return IPC_CODE_STATES.get(code) ?? null;
  const text = message.toLowerCase();
  for (const row of SDK_TEXT_STATES) {
    if (row.words.some((word) => word !== '' && text.includes(word.toLowerCase()))) return row.state;
  }
  return null;
}

/** At most this many characters of a message are kept and shown. */
export const MESSAGE_MAX = 300;

/** One line of printable text, cut at {@link MESSAGE_MAX}. */
export function cleanMessage(message: string): string {
  let out = '';
  for (const ch of message) {
    const code = ch.codePointAt(0) ?? 0;
    out += code < 0x20 || code === 0x7f ? ' ' : ch;
    if (out.length >= MESSAGE_MAX) break;
  }
  return out.trim().slice(0, MESSAGE_MAX);
}

export interface ReplyOutcome {
  /** The Connect's outcome, or the app state the text names. */
  state: OnePasswordOutcome | 'app-not-found' | 'app-too-old';
  /** The words to show for `no-answer` and the two app states; null otherwise. */
  message: string | null;
}

/** What the row says for a code that is neither expired nor link off: the helper was busy, or the call waited too long. */
export const CODE_NO_ANSWER = '1Password did not answer.';

/** What one helper reply means for the row. */
export function replyOutcome(reply: OnePasswordConnectReply): ReplyOutcome {
  if (reply.kind === 'ok') return { state: 'allowed', message: null };
  if (reply.kind === 'stopped') return { state: 'no-answer', message: cleanMessage(reply.message) || null };
  if (reply.kind === 'code') {
    if (reply.code === 'expired' || reply.code === 'link-off') return { state: reply.code, message: null };
    return { state: 'no-answer', message: CODE_NO_ANSWER };
  }
  if (reply.name === 'DesktopSessionExpired' || reply.name === 'AuthExpired')
    return { state: 'expired', message: null };
  const message = cleanMessage(reply.message) || null;
  if (message === null) return { state: 'no-answer', message };
  if (reply.name === 'RateLimitExceeded') return { state: 'no-answer', message };
  const known = sdkTextState(message);
  if (known === null || known === 'no-answer') return { state: 'no-answer', message };
  if (known === 'app-not-found' || known === 'app-too-old') return { state: known, message };
  return { state: known, message: null };
}
