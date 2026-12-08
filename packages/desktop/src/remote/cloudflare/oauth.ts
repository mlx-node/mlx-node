/**
 * Cloudflare OAuth for Portato's public client: PKCE S256, a random `state`, a fixed loopback redirect, offline access,
 * no client secret. `dash.cloudflare.com/oauth2/auth` is only ever opened in the system browser; the token and revoke
 * calls go out from here. Cloudflare's error text is never passed on: every failure is a fixed kind and sentence, and a
 * callback `error` is cut down to a short code.
 */

import { createHash, randomBytes } from 'node:crypto';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';

export const CLOUDFLARE_OAUTH_PORT = 47615;
export const CLOUDFLARE_REDIRECT_PATH = '/cloudflare/callback';
/** The callback URL on the loopback listener's port; Cloudflare's client registers the one on {@link CLOUDFLARE_OAUTH_PORT}. */
export function cloudflareRedirectUri(port: number): string {
  return `http://127.0.0.1:${port}/cloudflare/callback`;
}
export const CLOUDFLARE_REDIRECT_URI = cloudflareRedirectUri(CLOUDFLARE_OAUTH_PORT);

export const CLOUDFLARE_AUTH_ENDPOINT = 'https://dash.cloudflare.com/oauth2/auth';
export const CLOUDFLARE_TOKEN_ENDPOINT = 'https://dash.cloudflare.com/oauth2/token';
export const CLOUDFLARE_REVOKE_ENDPOINT = 'https://dash.cloudflare.com/oauth2/revoke';

/**
 * OAuth scope IDs, not API-token permission names: "Workers › Admin" is `workers-scripts.admin`. Workers Editor
 * (`workers-scripts.edit`) cannot create or delete a Worker, so the first upload answers 403. Dot style only.
 */
export const CLOUDFLARE_SCOPES: readonly string[] = [
  'workers-scripts.admin',
  'account-settings.read',
  'offline_access',
];

/** Cloudflare blocks requests that carry a default library agent (error 1010). */
export const CLOUDFLARE_USER_AGENT = 'Portato (+https://portato.si)';

const TOKEN_MAX_CHARS = 4096;
const CODE_MAX_CHARS = 2048;
const ERROR_MAX_CHARS = 64;
const DEFAULT_EXPIRES_IN_S = 3600;
const REQUEST_TIMEOUT_MS = 20_000;

/** Printable ASCII without spaces, 1 to `max` characters. */
function isPlainText(value: string, max: number): boolean {
  if (value.length === 0 || value.length > max) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return false;
  }
  return true;
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export interface CloudflarePkce {
  verifier: string;
  challenge: string;
  state: string;
}

/** A 43-character verifier (32 random bytes), its S256 challenge, and a 22-character state (16 random bytes). */
export function newCloudflarePkce(): CloudflarePkce {
  const verifier = randomBytes(32).toString('base64url');
  return {
    verifier,
    challenge: createHash('sha256').update(verifier, 'ascii').digest('base64url'),
    state: randomBytes(16).toString('base64url'),
  };
}

export function cloudflareAuthUrl(input: { clientId: string; pkce: CloudflarePkce; redirectUri?: string }): string {
  const params = new URLSearchParams([
    ['response_type', 'code'],
    ['client_id', input.clientId],
    ['redirect_uri', input.redirectUri ?? CLOUDFLARE_REDIRECT_URI],
    ['scope', CLOUDFLARE_SCOPES.join(' ')],
    ['state', input.pkce.state],
    ['code_challenge', input.pkce.challenge],
    ['code_challenge_method', 'S256'],
  ]);
  return `${CLOUDFLARE_AUTH_ENDPOINT}?${params.toString()}`;
}

/** What Cloudflare sent to the loopback listener. `other`: another path, or a missing, repeated or wrong `state`. */
export type CloudflareCallback = { kind: 'code'; code: string } | { kind: 'error'; error: string } | { kind: 'other' };

function isErrorCodeChar(c: number): boolean {
  return (
    (c >= 0x61 && c <= 0x7a) || // a-z
    (c >= 0x41 && c <= 0x5a) || // A-Z
    (c >= 0x30 && c <= 0x39) || // 0-9
    c === 0x5f || // _
    c === 0x2d || // -
    c === 0x2e // .
  );
}

/** The `error` value cut to {@link ERROR_MAX_CHARS}, or `unknown_error` when it holds anything but a code's characters. */
function errorCode(value: string): string {
  const cut = value.slice(0, ERROR_MAX_CHARS);
  if (cut === '') return 'unknown_error';
  for (let i = 0; i < cut.length; i++) if (!isErrorCodeChar(cut.charCodeAt(i))) return 'unknown_error';
  return cut;
}

/** A request target (`/cloudflare/callback?code=…&state=…`) read against the sign-in's `state`. */
export function parseCloudflareCallback(target: string, state: string): CloudflareCallback {
  let url: URL;
  try {
    url = new URL(target, 'http://127.0.0.1');
  } catch {
    return { kind: 'other' };
  }
  if (url.pathname !== CLOUDFLARE_REDIRECT_PATH) return { kind: 'other' };
  const states = url.searchParams.getAll('state');
  if (states.length !== 1 || states[0] !== state) return { kind: 'other' };
  const error = url.searchParams.get('error');
  if (error !== null) return { kind: 'error', error: errorCode(error) };
  const codes = url.searchParams.getAll('code');
  if (codes.length === 0 || codes[0] === '') return { kind: 'error', error: 'missing_code' };
  if (codes.length !== 1 || !isPlainText(codes[0]!, CODE_MAX_CHARS)) return { kind: 'error', error: 'invalid_code' };
  return { kind: 'code', code: codes[0]! };
}

export interface CloudflareTokens {
  accessToken: string;
  /** Cloudflare rotates it on every refresh: the old one stops working once a refresh has used it. */
  refreshToken: string | null;
  /** Epoch ms. */
  expiresAt: number;
}

export class CloudflareOAuthError extends Error {
  readonly kind: 'invalid-grant' | 'network' | 'other';

  constructor(kind: 'invalid-grant' | 'network' | 'other', message: string) {
    super(message);
    this.name = 'CloudflareOAuthError';
    this.kind = kind;
  }
}

const UNREADABLE = 'Cloudflare sent a sign-in answer Portato could not read.';

function readTokens(json: unknown, now: number): CloudflareTokens {
  const r = record(json);
  if (r === null || typeof r.access_token !== 'string' || !isPlainText(r.access_token, TOKEN_MAX_CHARS)) {
    throw new CloudflareOAuthError('other', UNREADABLE);
  }
  if (r.token_type !== undefined && (typeof r.token_type !== 'string' || r.token_type.toLowerCase() !== 'bearer')) {
    throw new CloudflareOAuthError('other', UNREADABLE);
  }
  let refreshToken: string | null = null;
  if (r.refresh_token !== undefined && r.refresh_token !== null) {
    if (typeof r.refresh_token !== 'string' || !isPlainText(r.refresh_token, TOKEN_MAX_CHARS)) {
      throw new CloudflareOAuthError('other', UNREADABLE);
    }
    refreshToken = r.refresh_token;
  }
  const expiresIn =
    typeof r.expires_in === 'number' && Number.isFinite(r.expires_in) && r.expires_in > 0
      ? r.expires_in
      : DEFAULT_EXPIRES_IN_S;
  return { accessToken: r.access_token, refreshToken, expiresAt: now + expiresIn * 1000 };
}

/** One form POST. `null`: no answer arrived (offline, timeout, the body broke off). */
async function postForm(
  fetchImpl: typeof fetch,
  url: string,
  form: ReadonlyArray<readonly [string, string]>,
): Promise<{ status: number; json: unknown } | null> {
  let response: Response;
  let body: string;
  try {
    response = await fetchImpl(url, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/x-www-form-urlencoded',
        'User-Agent': CLOUDFLARE_USER_AGENT,
      },
      body: new URLSearchParams(form.map(([k, v]) => [k, v])).toString(),
      redirect: 'manual',
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    body = await response.text();
  } catch {
    return null;
  }
  let json: unknown;
  try {
    json = body === '' ? undefined : JSON.parse(body);
  } catch {
    json = undefined;
  }
  return { status: response.status, json };
}

async function tokenCall(
  form: ReadonlyArray<readonly [string, string]>,
  fetchImpl: typeof fetch,
  now: () => number,
): Promise<CloudflareTokens> {
  const reply = await postForm(fetchImpl, CLOUDFLARE_TOKEN_ENDPOINT, form);
  if (reply === null) throw new CloudflareOAuthError('network', 'Portato could not reach Cloudflare.');
  if (reply.status === 200) return readTokens(reply.json, now());
  if (record(reply.json)?.error === 'invalid_grant') {
    throw new CloudflareOAuthError(
      'invalid-grant',
      'Cloudflare no longer accepts this sign-in. Connect Cloudflare again.',
    );
  }
  throw new CloudflareOAuthError('other', `Cloudflare refused the sign-in (HTTP ${reply.status}).`);
}

export function exchangeCloudflareCode(input: {
  clientId: string;
  code: string;
  verifier: string;
  redirectUri?: string;
  fetch?: typeof fetch;
  now?: () => number;
}): Promise<CloudflareTokens> {
  return tokenCall(
    [
      ['grant_type', 'authorization_code'],
      ['code', input.code],
      ['redirect_uri', input.redirectUri ?? CLOUDFLARE_REDIRECT_URI],
      ['client_id', input.clientId],
      ['code_verifier', input.verifier],
    ],
    input.fetch ?? fetch,
    input.now ?? Date.now,
  );
}

/** The answer's `refreshToken` replaces the one passed in: Cloudflare ends the old one, and a reuse ends the chain. */
export function refreshCloudflareToken(input: {
  clientId: string;
  refreshToken: string;
  fetch?: typeof fetch;
  now?: () => number;
}): Promise<CloudflareTokens> {
  return tokenCall(
    [
      ['grant_type', 'refresh_token'],
      ['refresh_token', input.refreshToken],
      ['client_id', input.clientId],
    ],
    input.fetch ?? fetch,
    input.now ?? Date.now,
  );
}

/** The token a revoke of this grant sends: its refresh token, or the access token of a grant sent without one. */
export function cloudflareRevokeTarget(grant: CloudflareTokens): {
  token: string;
  hint: 'refresh_token' | 'access_token';
} {
  return grant.refreshToken !== null
    ? { token: grant.refreshToken, hint: 'refresh_token' }
    : { token: grant.accessToken, hint: 'access_token' };
}

/**
 * Asks Cloudflare to end this grant; never throws. `revoked` on HTTP 200 (RFC 7009 answers 200 for a token it does not
 * know too), `try-again` when no answer came or it was 429 or 5xx, else `refused`.
 */
export async function revokeCloudflareToken(input: {
  clientId: string;
  grant: CloudflareTokens;
  fetch?: typeof fetch;
}): Promise<'revoked' | 'try-again' | 'refused'> {
  const target = cloudflareRevokeTarget(input.grant);
  const reply = await postForm(input.fetch ?? fetch, CLOUDFLARE_REVOKE_ENDPOINT, [
    ['client_id', input.clientId],
    ['token_type_hint', target.hint],
    ['token', target.token],
  ]);
  if (reply === null || reply.status === 429 || reply.status >= 500) return 'try-again';
  return reply.status === 200 ? 'revoked' : 'refused';
}

export interface CloudflareLoopback {
  port: number;
  close(): void;
}

const PAGE_STYLE =
  'body{margin:0;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#fff;color:#111;display:flex;min-height:100vh;align-items:center;justify-content:center}' +
  '@media (prefers-color-scheme:dark){body{background:#141414;color:#eee}}' +
  'main{max-width:420px;padding:32px;text-align:center}h1{font-size:20px;font-weight:500;margin:0 0 8px}p{margin:0;opacity:.7}';

function page(title: string, line: string): string {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title><style>${PAGE_STYLE}</style></head><body><main><h1>${title}</h1><p>${line}</p></main></body></html>`;
}

const CALLBACK_PAGES: Readonly<Record<'connected' | 'failed', string>> = {
  connected: page('Cloudflare is connected to Portato', 'You can close this tab.'),
  failed: page(
    'Cloudflare was not connected',
    'Nothing changed. Go back to Portato to try again. You can close this tab.',
  ),
};

function answer(res: ServerResponse, body: string): void {
  res.writeHead(200, {
    'Content-Type': 'text/html; charset=utf-8',
    'Cache-Control': 'no-store',
    'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'",
    'Referrer-Policy': 'no-referrer',
    Connection: 'close',
  });
  res.end(body);
}

/**
 * Binds 127.0.0.1:<port> (default {@link CLOUDFLARE_OAUTH_PORT}: the redirect URI registered with Cloudflare names
 * it). `onAnswer` runs once, for the first `GET /cloudflare/callback` that carries this sign-in's `state`; the page
 * it resolves to is the reply, and the listener closes after it, or once the browser drops that request. Every other
 * request gets 404 and changes nothing.
 * `close` (a cancel, a timeout) drops any open connection too.
 */
export function startCloudflareLoopback(
  state: string,
  onAnswer: (cb: Exclude<CloudflareCallback, { kind: 'other' }>) => Promise<'connected' | 'failed'>,
  opts?: { port?: number },
): Promise<CloudflareLoopback> {
  const port = opts?.port ?? CLOUDFLARE_OAUTH_PORT;
  let taken = false;
  const server: Server = createServer((req: IncomingMessage, res: ServerResponse) => {
    const cb: CloudflareCallback =
      req.method === 'GET' ? parseCloudflareCallback(req.url ?? '', state) : { kind: 'other' };
    if (cb.kind === 'other' || taken) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8', Connection: 'close' });
      res.end('Not found');
      return;
    }
    taken = true;
    // Not `finish`: a tab closed before the answer is sent never finishes, and the port would stay taken.
    res.on('close', () => {
      server.close();
      server.closeIdleConnections();
    });
    void onAnswer(cb).then(
      (result) => answer(res, CALLBACK_PAGES[result]),
      () => answer(res, CALLBACK_PAGES.failed),
    );
  });
  server.keepAliveTimeout = 1000;
  return new Promise((resolve, reject) => {
    const failed = (error: NodeJS.ErrnoException): void => {
      reject(
        error.code === 'EADDRINUSE'
          ? new Error(
              `Port ${port} is in use by another app, so Cloudflare cannot send the sign-in back to Portato. Close that app and try again.`,
            )
          : error,
      );
    };
    server.once('error', failed);
    server.listen({ host: '127.0.0.1', port, exclusive: true }, () => {
      server.removeListener('error', failed);
      server.on('error', () => {});
      const address = server.address();
      if (address === null || typeof address === 'string') {
        server.close();
        reject(new Error('no port'));
        return;
      }
      resolve({
        port: address.port,
        close: () => {
          server.close();
          server.closeAllConnections();
        },
      });
    });
  });
}

const TOKEN_TEMPLATE_PERMISSIONS = [
  { key: 'workers_scripts', type: 'edit' },
  { key: 'account_settings', type: 'read' },
] as const;

/**
 * The dashboard's account API token form, filled with the two permissions the relay needs.
 * https://developers.cloudflare.com/fundamentals/api/how-to/account-owned-token-template/
 */
export function cloudflareTokenTemplateUrl(): string {
  const keys = encodeURIComponent(JSON.stringify(TOKEN_TEMPLATE_PERMISSIONS));
  return `https://dash.cloudflare.com/?to=/:account/api-tokens&permissionGroupKeys=${keys}&name=${encodeURIComponent('Portato relay')}`;
}
