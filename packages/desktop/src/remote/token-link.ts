/**
 * An mlx serve server's bearer token kept in 1Password. The Password book sets the link (`set-token-link`); each connect
 * reads the token through the 1Password helper with one `resolve-key`, waits at most {@link TOKEN_LINK_WAIT_MS}, and
 * hands it to the engine target, the only place it is kept: never `secrets.json`, `config.json` or a log. A failure is
 * a helper code and a fixed line, never 1Password's text. Electron-free; type-only with respect to
 * `@mlx-node/dashboard`.
 */

import type { ApiErrorCode, RemoteTokenLink } from '@mlx-node/dashboard';

import {
  isHelperAccount,
  isHelperCode,
  isHelperId,
  isHelperSecret,
  type HelperCode,
  type HelperRequest,
  type RelayRequest,
} from '../onepassword/protocol.js';

/** The dashboard's `REMOTE_TOKEN_LINK_WAIT_MS` (pinned equal by test): MAIN imports nothing from it at runtime. */
export const TOKEN_LINK_WAIT_MS = 2 * 60_000;

/** A link with exactly its five fields, null for null, `'invalid'` for anything else. */
export function readRemoteTokenLink(value: unknown): RemoteTokenLink | null | 'invalid' {
  if (value === null) return null;
  if (typeof value !== 'object' || Array.isArray(value)) return 'invalid';
  const fields = value as Record<string, unknown>;
  const { account, vaultId, itemId, sectionId, fieldId } = fields;
  if (Object.keys(fields).length !== 5 || !isHelperAccount(account)) return 'invalid';
  if (!isHelperId(vaultId) || !isHelperId(itemId) || !isHelperId(fieldId)) return 'invalid';
  if (sectionId !== null && !isHelperId(sectionId)) return 'invalid';
  return { account, vaultId, itemId, sectionId, fieldId };
}

/**
 * Whether a Control Panel relay `resolve-key` names a saved server's token link: the token lives only in the helper and
 * the engine target, so MAIN answers such a call `not-allowed` without asking the helper.
 */
export function readsTokenLink(request: RelayRequest, links: readonly RemoteTokenLink[]): boolean {
  return request.op === 'resolve-key' && links.some((link) => sameTokenLink(link, request));
}

/** Whether two links name the same field. */
export function sameTokenLink(a: RemoteTokenLink, b: RemoteTokenLink): boolean {
  return (
    a.account === b.account &&
    a.vaultId === b.vaultId &&
    a.itemId === b.itemId &&
    a.sectionId === b.sectionId &&
    a.fieldId === b.fieldId
  );
}

/** The `resolve-key` call that reads the token. */
export function tokenLinkRequest(link: RemoteTokenLink): HelperRequest {
  const { account, vaultId, itemId, sectionId, fieldId } = link;
  return { op: 'resolve-key', account, vaultId, itemId, sectionId, fieldId };
}

export type TokenRead = { token: string } | { code: HelperCode };

/** A bearer token is printable ASCII with no space; anything else would break the request header. */
function isBearerText(value: string): boolean {
  if (value === '') return false;
  for (let at = 0; at < value.length; at += 1) {
    const code = value.charCodeAt(at);
    if (code < 0x21 || code > 0x7e) return false;
  }
  return true;
}

/**
 * A `resolve-key` reply as a token, trimmed, or the code it failed with: `not-allowed` for a value that is no bearer
 * token, `failed` for a stopped helper or any reply that is not a key or a code.
 */
export function readTokenReply(reply: unknown): TokenRead {
  if (typeof reply !== 'object' || reply === null || Array.isArray(reply)) return { code: 'failed' };
  const fields = reply as Record<string, unknown>;
  if (fields.kind === 'code') return isHelperCode(fields.code) ? { code: fields.code } : { code: 'failed' };
  if (fields.kind !== 'key-secret' || Object.keys(fields).length !== 2 || !isHelperSecret(fields.value)) {
    return { code: 'failed' };
  }
  const token = fields.value.trim();
  return isBearerText(token) ? { token } : { code: 'not-allowed' };
}

/**
 * Reads the linked token with one call to the helper. No answer within `waitMs` is `timed-out`; the late answer is
 * dropped, one handled before the timer runs included (`performance.now()` decides). A throw is `failed`. `stop`
 * aborting answers `timed-out` at once. Either way the call's `cancel` aborts, so the helper reads no item for a token
 * nobody waits for.
 */
export function readLinkedToken(
  call: (request: HelperRequest, cancel: AbortSignal) => Promise<unknown>,
  link: RemoteTokenLink,
  waitMs: number = TOKEN_LINK_WAIT_MS,
  stop?: AbortSignal,
): Promise<TokenRead> {
  if (stop?.aborted === true) return Promise.resolve({ code: 'timed-out' });
  const until = performance.now() + waitMs;
  const cancel = new AbortController();
  return new Promise((resolve) => {
    let done = false;
    const finish = (read: TokenRead): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      stop?.removeEventListener('abort', giveUp);
      resolve(performance.now() < until ? read : { code: 'timed-out' });
    };
    const giveUp = (): void => {
      cancel.abort();
      finish({ code: 'timed-out' });
    };
    const timer = setTimeout(giveUp, waitMs);
    timer.unref?.();
    stop?.addEventListener('abort', giveUp, { once: true });
    let answer: Promise<unknown>;
    try {
      answer = call(tokenLinkRequest(link), cancel.signal);
    } catch {
      finish({ code: 'failed' });
      return;
    }
    answer.then(
      (reply) => finish(readTokenReply(reply)),
      () => finish({ code: 'failed' }),
    );
  });
}

/** The connect error lines of a token that 1Password did not give. */
export const TOKEN_LINK_TEXT = {
  timedOut: '1Password did not answer in 2 minutes. Nothing was sent to the server.',
  linkOff: 'Turn on Integrate with 1Password SDKs in 1Password, then connect again.',
  gone: 'The token is no longer in 1Password. Link it again in the Password book.',
  notToken: '1Password gave a value that Portato cannot send as a token.',
  failed: '1Password did not give the token. Nothing was sent to the server.',
  /** The token came in time, and the connect then waited behind another remote action past the 2 minutes. */
  late: 'Connecting took more than 2 minutes. Nothing was sent to the server.',
} as const;

export interface TokenLinkFailure {
  code: Extract<ApiErrorCode, 'E_TIMEOUT' | 'E_UNAVAILABLE'>;
  message: string;
  /** The helper code. */
  reason: HelperCode;
}

/** The connect failure for a helper code: one fixed line each, the code as the reason. */
export function tokenLinkFailure(code: HelperCode): TokenLinkFailure {
  switch (code) {
    case 'timed-out':
      return { code: 'E_TIMEOUT', message: TOKEN_LINK_TEXT.timedOut, reason: code };
    case 'link-off':
      return { code: 'E_UNAVAILABLE', message: TOKEN_LINK_TEXT.linkOff, reason: code };
    case 'not-found':
    case 'no-field':
      return { code: 'E_UNAVAILABLE', message: TOKEN_LINK_TEXT.gone, reason: code };
    case 'not-allowed':
      return { code: 'E_UNAVAILABLE', message: TOKEN_LINK_TEXT.notToken, reason: code };
    default:
      return { code: 'E_UNAVAILABLE', message: TOKEN_LINK_TEXT.failed, reason: code };
  }
}
