/**
 * Google OAuth for a "Desktop app" client: PKCE S256, a random `state`, a loopback redirect, offline access. Only
 * `oauth2.googleapis.com` is called from here (token and revoke); `accounts.google.com` is only ever opened in the
 * system browser. Google's error text is never passed on: every answer is a fixed code.
 */

import { createHash, randomBytes } from 'node:crypto';

import { googleRequest, OAUTH_ORIGIN, record, text } from '../gmail/http.js';
import type { GmailSignInOutcome, GmailSignInPurpose } from './types.js';

/** A token longer than this is not one Google gave. */
export const TOKEN_MAX_CHARS = 4096;

/** Printable ASCII without spaces, 1 to {@link TOKEN_MAX_CHARS} characters. */
export function isTokenText(value: string): boolean {
  if (value.length === 0 || value.length > TOKEN_MAX_CHARS) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return false;
  }
  return true;
}

export const AUTH_ENDPOINT = 'https://accounts.google.com/o/oauth2/v2/auth';
export const SCOPE_READ = 'https://www.googleapis.com/auth/gmail.readonly';
export const SCOPE_SEND = 'https://www.googleapis.com/auth/gmail.send';

/** The client of this build: env `PORTATO_GOOGLE_CLIENT_ID` and `PORTATO_GOOGLE_CLIENT_SECRET`. */
export interface GoogleClient {
  id: string;
  secret: string;
}

export const CLIENT_ID_ENV = 'PORTATO_GOOGLE_CLIENT_ID';
export const CLIENT_SECRET_ENV = 'PORTATO_GOOGLE_CLIENT_SECRET';

function plainValue(value: string | undefined): string | null {
  const v = (value ?? '').trim();
  if (v === '' || v.length > 512) return null;
  for (let i = 0; i < v.length; i++) {
    const c = v.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return null;
  }
  return v;
}

/** The client when both variables hold a value without spaces, else null: Gmail is then unavailable in this build. */
export function readGoogleClient(env: NodeJS.ProcessEnv): GoogleClient | null {
  const id = plainValue(env[CLIENT_ID_ENV]);
  const secret = plainValue(env[CLIENT_SECRET_ENV]);
  return id === null || secret === null ? null : { id, secret };
}

export interface Pkce {
  verifier: string;
  challenge: string;
  state: string;
}

/** A 43-character verifier (32 random bytes), its S256 challenge, and a 22-character state. */
export function newPkce(): Pkce {
  const verifier = randomBytes(32).toString('base64url');
  return { verifier, challenge: challengeOf(verifier), state: randomBytes(16).toString('base64url') };
}

export function challengeOf(verifier: string): string {
  return createHash('sha256').update(verifier, 'ascii').digest('base64url');
}

/**
 * Both purposes ask for the whole set: Google does not support incremental authorization for installed apps, and
 * Allow sending must read the profile with its new token to prove it is the connected account.
 */
export function scopesFor(_purpose: GmailSignInPurpose): string[] {
  return [SCOPE_READ, SCOPE_SEND];
}

export function authUrl(input: {
  clientId: string;
  redirectUri: string;
  pkce: Pkce;
  purpose: GmailSignInPurpose;
  loginHint?: string | null;
}): string {
  // `consent` makes Google give a refresh token on every sign-in; `select_account` lets an Add pick another account.
  const prompt = input.loginHint === undefined || input.loginHint === null ? 'consent select_account' : 'consent';
  const params = new URLSearchParams([
    ['client_id', input.clientId],
    ['redirect_uri', input.redirectUri],
    ['response_type', 'code'],
    ['scope', scopesFor(input.purpose).join(' ')],
    ['code_challenge', input.pkce.challenge],
    ['code_challenge_method', 'S256'],
    ['state', input.pkce.state],
    ['access_type', 'offline'],
    ['prompt', prompt],
    ['include_granted_scopes', 'true'],
  ]);
  if (input.loginHint !== undefined && input.loginHint !== null) params.set('login_hint', input.loginHint);
  return `${AUTH_ENDPOINT}?${params.toString()}`;
}

/** What Google sent to the loopback listener. */
export type CallbackQuery =
  | { kind: 'code'; code: string }
  | { kind: 'error'; outcome: Exclude<GmailSignInOutcome, 'connected' | 'send-allowed'> }
  /** Another path, a missing or wrong `state`: not this sign-in's answer. */
  | { kind: 'other' };

/** The Google `error` value as an outcome. */
export function errorOutcome(error: string): 'refused' | 'blocked' | 'failed' {
  if (error === 'access_denied') return 'refused';
  if (error === 'admin_policy_enforced' || error === 'org_internal') return 'blocked';
  return 'failed';
}

/** A request target (`/callback?code=…&state=…`) read against the sign-in's `state`. */
export function parseCallback(target: string, state: string): CallbackQuery {
  let url: URL;
  try {
    url = new URL(target, 'http://127.0.0.1');
  } catch {
    return { kind: 'other' };
  }
  if (url.pathname !== '/callback' || url.searchParams.getAll('state').length !== 1) return { kind: 'other' };
  if (url.searchParams.get('state') !== state) return { kind: 'other' };
  const error = url.searchParams.get('error');
  if (error !== null) return { kind: 'error', outcome: errorOutcome(error) };
  const codes = url.searchParams.getAll('code');
  if (codes.length !== 1 || codes[0] === '' || codes[0]!.length > 2048) return { kind: 'error', outcome: 'failed' };
  return { kind: 'code', code: codes[0]! };
}

/** The scopes of a space-separated `scope` value. */
export function parseScopes(value: string): string[] {
  const out: string[] = [];
  for (const piece of value.split(' ')) if (piece !== '' && !out.includes(piece)) out.push(piece);
  return out;
}

export function grants(scopes: readonly string[]): { canRead: boolean; canSend: boolean } {
  return { canRead: scopes.includes(SCOPE_READ), canSend: scopes.includes(SCOPE_SEND) };
}

export interface TokenGrant {
  accessToken: string;
  /** Epoch ms. */
  expiresAt: number;
  /** Absent on a refresh, and on a sign-in Google did not give a new one for. */
  refreshToken: string | null;
  /** null when the answer named none (a refresh may leave it out). */
  scopes: string[] | null;
}

export type TokenResult =
  | { kind: 'ok'; grant: TokenGrant }
  /** `invalid_grant`: the refresh token or the code is no longer valid. */
  | { kind: 'invalid-grant' }
  | { kind: 'failed'; offline: boolean };

export interface OAuthDeps {
  fetch: typeof fetch;
  /** The token and revoke origin; production leaves it at Google's. */
  oauthBase?: string;
  now: () => number;
  /** Ends the call at once (the app quits, the sign-in is cancelled). */
  signal?: AbortSignal;
}

function readGrant(json: unknown, now: number): TokenGrant | null {
  const r = record(json);
  if (r === null) return null;
  const access = text(r.access_token);
  const expires = typeof r.expires_in === 'number' && Number.isFinite(r.expires_in) ? r.expires_in : 3600;
  if (!isTokenText(access)) return null;
  const refresh = text(r.refresh_token);
  return {
    accessToken: access,
    expiresAt: now + Math.max(60, Math.min(expires, 24 * 3600)) * 1000,
    refreshToken: refresh !== '' && isTokenText(refresh) ? refresh : null,
    scopes: typeof r.scope === 'string' ? parseScopes(r.scope) : null,
  };
}

async function tokenCall(form: Array<[string, string]>, deps: OAuthDeps): Promise<TokenResult> {
  const reply = await googleRequest({
    fetch: deps.fetch,
    baseUrl: deps.oauthBase ?? OAUTH_ORIGIN,
    method: 'POST',
    path: '/token',
    body: { form },
    signal: deps.signal,
  });
  if (reply.kind === 'failed') return { kind: 'failed', offline: reply.code === 'offline' || reply.code === 'timeout' };
  if (reply.status === 200) {
    const grant = readGrant(reply.json, deps.now());
    return grant === null ? { kind: 'failed', offline: false } : { kind: 'ok', grant };
  }
  if (record(reply.json)?.error === 'invalid_grant') return { kind: 'invalid-grant' };
  return { kind: 'failed', offline: false };
}

export function exchangeCode(
  input: { client: GoogleClient; code: string; verifier: string; redirectUri: string },
  deps: OAuthDeps,
): Promise<TokenResult> {
  return tokenCall(
    [
      ['code', input.code],
      ['client_id', input.client.id],
      ['client_secret', input.client.secret],
      ['redirect_uri', input.redirectUri],
      ['grant_type', 'authorization_code'],
      ['code_verifier', input.verifier],
    ],
    deps,
  );
}

export function refreshAccess(client: GoogleClient, refreshToken: string, deps: OAuthDeps): Promise<TokenResult> {
  return tokenCall(
    [
      ['client_id', client.id],
      ['client_secret', client.secret],
      ['refresh_token', refreshToken],
      ['grant_type', 'refresh_token'],
    ],
    deps,
  );
}

/** Asks Google to end the grant of this token. True when Google said so (or that the token is already gone). */
export async function revokeToken(token: string, deps: OAuthDeps): Promise<boolean> {
  const reply = await googleRequest({
    fetch: deps.fetch,
    baseUrl: deps.oauthBase ?? OAUTH_ORIGIN,
    method: 'POST',
    path: '/revoke',
    body: { form: [['token', token]] },
    signal: deps.signal,
  });
  return reply.kind === 'response' && (reply.status === 200 || record(reply.json)?.error === 'invalid_token');
}
