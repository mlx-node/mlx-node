/**
 * What an SDK error means, as a {@link HelperCode}: every op except Connect answers with one of these, so no SDK text
 * leaves the helper on a path that reads items.
 */

import type { HelperCode, HelperSdkErrorName } from './protocol.js';

type ErrorClass = abstract new (...args: never[]) => Error;

/** The SDK's three typed error classes. */
export interface SdkErrorClasses {
  DesktopSessionExpiredError: ErrorClass;
  RateLimitExceededError: ErrorClass;
  AuthExpiredError: ErrorClass;
}

export function sdkErrorName(sdk: SdkErrorClasses | null, error: unknown): HelperSdkErrorName | null {
  if (sdk === null) return null;
  if (error instanceof sdk.DesktopSessionExpiredError) return 'DesktopSessionExpired';
  if (error instanceof sdk.RateLimitExceededError) return 'RateLimitExceeded';
  if (error instanceof sdk.AuthExpiredError) return 'AuthExpired';
  return null;
}

/** The prefix of the IPC library's own failures, followed by its numeric code. */
const IPC_FAILURE = 'ipc operation failed:';

/**
 * The code after "IPC operation failed:" in an SDK message, or null when there is none. The same parser as the
 * dashboard's `outcome.ts`, kept apart so the helper imports nothing of the app.
 */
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

/**
 * -3 (macOS) and -2 (Linux, Windows): 1Password has no SDK endpoint, its "Integrate with 1Password SDKs" is off or it
 * is not running. -4: the channel to it broke, and the client that saw it is not used again.
 */
export function helperCode(sdk: SdkErrorClasses | null, error: unknown): HelperCode {
  const name = sdkErrorName(sdk, error);
  if (name === 'DesktopSessionExpired' || name === 'AuthExpired') return 'expired';
  if (name === 'RateLimitExceeded') return 'rate-limited';
  const code = ipcFailureCode(error instanceof Error ? error.message : String(error));
  if (code === -3 || code === -2) return 'link-off';
  if (code === -4) return 'channel';
  return 'failed';
}
