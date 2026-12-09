/**
 * The few Cloudflare REST calls that deploy and remove the relay Worker in the user's own account. Every answer is read
 * as Cloudflare's `{ success, errors, messages, result }` envelope; a failure becomes a {@link CloudflareApiError} whose
 * message is Portato's own sentence plus Cloudflare's numeric codes, never Cloudflare's text.
 */

import { CLOUDFLARE_USER_AGENT } from './oauth.js';

export const CLOUDFLARE_API_BASE = 'https://api.cloudflare.com/client/v4';

const REQUEST_TIMEOUT_MS = 60_000;
const TOKEN_MAX_CHARS = 4096;
const MAX_CODES = 8;
/** `GET /accounts` takes at most 50 per page. */
const ACCOUNTS_PER_PAGE = 50;
const MAX_ACCOUNT_PAGES = 20;

const RELAY_MODULE = 'relay.mjs';
const RELAY_CLASS = 'RelayDurableObject';

const CODE_AUTH = [10000, 9109, 10001];
const CODE_NOT_FOUND = 10007;
const CODE_NAME_TAKEN = 10031;
/** A Worker past the Free plan's daily request limit answers with error 1027. */
const CODE_LIMIT = 1027;

export type CloudflareErrorKind = 'auth' | 'limit' | 'not-found' | 'conflict' | 'network' | 'other';

function codesText(status: number, codes: readonly number[]): string {
  if (codes.length === 1) return ` (code ${codes[0]})`;
  if (codes.length > 1) return ` (codes ${codes.join(', ')})`;
  return status > 0 ? ` (HTTP ${status})` : '';
}

function messageFor(kind: CloudflareErrorKind, status: number, codes: readonly number[]): string {
  const tail = codesText(status, codes);
  switch (kind) {
    case 'auth':
      return `Cloudflare did not accept Portato's access${tail}.`;
    case 'limit':
      return `Your Cloudflare account reached a limit of its plan${tail}.`;
    case 'not-found':
      return `Cloudflare could not find what Portato asked for${tail}.`;
    case 'conflict':
      return `That workers.dev name is already taken${tail}.`;
    case 'network':
      return 'Portato could not reach Cloudflare.';
    case 'other':
      return `Cloudflare refused the request${tail}.`;
  }
}

export class CloudflareApiError extends Error {
  /** 0 when no HTTP answer arrived, or the request was never sent. */
  readonly status: number;
  readonly codes: readonly number[];
  readonly kind: CloudflareErrorKind;

  constructor(kind: CloudflareErrorKind, status: number, codes: readonly number[], message?: string) {
    super(message ?? messageFor(kind, status, codes));
    this.name = 'CloudflareApiError';
    this.kind = kind;
    this.status = status;
    this.codes = codes;
  }
}

function unreadable(status: number): CloudflareApiError {
  return new CloudflareApiError('other', status, [], 'Cloudflare sent an answer Portato could not read.');
}

export interface CloudflareApi {
  /** An OAuth access token or an account API token. */
  token: string;
  fetch?: typeof fetch;
  baseUrl?: string;
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function isTokenText(value: string): boolean {
  if (value.length === 0 || value.length > TOKEN_MAX_CHARS) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return false;
  }
  return true;
}

function isAsciiAlnum(c: number): boolean {
  return (c >= 0x30 && c <= 0x39) || (c >= 0x41 && c <= 0x5a) || (c >= 0x61 && c <= 0x7a);
}

/** `text` holds `number` as a whole word: no letter or digit right before or after it. */
function hasNumberWord(text: string, number: string): boolean {
  let from = 0;
  for (;;) {
    const at = text.indexOf(number, from);
    if (at === -1) return false;
    const before = at === 0 ? -1 : text.charCodeAt(at - 1);
    const after = at + number.length >= text.length ? -1 : text.charCodeAt(at + number.length);
    if (!isAsciiAlnum(before) && !isAsciiAlnum(after)) return true;
    from = at + 1;
  }
}

function kindOf(status: number, codes: readonly number[], body: string): CloudflareErrorKind {
  if (status === 429 || codes.includes(CODE_LIMIT) || hasNumberWord(body, String(CODE_LIMIT))) return 'limit';
  if (status === 401 || status === 403 || codes.some((code) => CODE_AUTH.includes(code))) return 'auth';
  if (status === 404 || codes.includes(CODE_NOT_FOUND)) return 'not-found';
  if (codes.includes(CODE_NAME_TAKEN)) return 'conflict';
  return 'other';
}

interface Envelope {
  success: boolean;
  codes: number[];
  result: unknown;
  /** `result_info.total_pages` of a list, when Cloudflare sends it. */
  totalPages: number | null;
}

function readEnvelope(body: string): Envelope | null {
  let raw: unknown;
  try {
    raw = JSON.parse(body);
  } catch {
    return null;
  }
  const r = record(raw);
  if (r === null || typeof r.success !== 'boolean') return null;
  const codes: number[] = [];
  if (Array.isArray(r.errors)) {
    for (const entry of r.errors) {
      const code = record(entry)?.code;
      if (typeof code !== 'number' || !Number.isSafeInteger(code) || code < 0 || codes.includes(code)) continue;
      if (codes.length < MAX_CODES) codes.push(code);
    }
  }
  const totalPages = record(r.result_info)?.total_pages;
  return {
    success: r.success,
    codes,
    result: r.result,
    totalPages: typeof totalPages === 'number' && Number.isSafeInteger(totalPages) ? totalPages : null,
  };
}

type Method = 'GET' | 'PUT' | 'POST' | 'DELETE';

/** One call; resolves to the envelope when Cloudflare reports success, else throws a CloudflareApiError. */
async function send(
  api: CloudflareApi,
  method: Method,
  path: string,
  body?: { json: unknown } | { form: FormData },
): Promise<Envelope> {
  if (!isTokenText(api.token)) throw new CloudflareApiError('auth', 0, [], 'That Cloudflare token is not valid.');
  const headers: Record<string, string> = {
    Accept: 'application/json',
    Authorization: `Bearer ${api.token}`,
    'User-Agent': CLOUDFLARE_USER_AGENT,
  };
  let payload: string | FormData | undefined;
  if (body !== undefined && 'json' in body) {
    headers['Content-Type'] = 'application/json';
    payload = JSON.stringify(body.json);
  } else if (body !== undefined) {
    payload = body.form;
  }
  let response: Response;
  try {
    response = await (api.fetch ?? fetch)(`${api.baseUrl ?? CLOUDFLARE_API_BASE}${path}`, {
      method,
      headers,
      body: payload,
      redirect: 'manual',
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
  } catch {
    throw new CloudflareApiError('network', 0, []);
  }
  const ok = response.status >= 200 && response.status < 300;
  let text: string;
  try {
    text = await response.text();
  } catch {
    // The status arrived: a refusal stays a refusal, and a success whose body broke stays unknown.
    if (ok) throw unreadable(response.status);
    throw new CloudflareApiError(kindOf(response.status, [], ''), response.status, []);
  }
  const envelope = readEnvelope(text);
  if (ok && envelope?.success === true) return envelope;
  if (ok && envelope === null) throw unreadable(response.status);
  const codes = envelope?.codes ?? [];
  throw new CloudflareApiError(kindOf(response.status, codes, text), response.status, codes);
}

async function call(
  api: CloudflareApi,
  method: Method,
  path: string,
  body?: { json: unknown } | { form: FormData },
): Promise<unknown> {
  return (await send(api, method, path, body)).result;
}

function segment(value: string): string {
  return encodeURIComponent(value);
}

export interface CloudflareAccount {
  id: string;
  name: string;
}

function readAccounts(result: unknown): CloudflareAccount[] {
  if (!Array.isArray(result)) throw unreadable(200);
  const accounts: CloudflareAccount[] = [];
  for (const entry of result) {
    const r = record(entry);
    if (r === null || typeof r.id !== 'string' || r.id === '' || typeof r.name !== 'string') throw unreadable(200);
    accounts.push({ id: r.id, name: r.name });
  }
  return accounts;
}

/**
 * Hands `visit` the accounts the token can reach, page after page, until it returns true, `total_pages` is reached
 * (without it, a short page), or 20 pages are read.
 */
async function eachAccountPage(api: CloudflareApi, visit: (accounts: CloudflareAccount[]) => boolean): Promise<void> {
  for (let page = 1; page <= MAX_ACCOUNT_PAGES; page += 1) {
    const envelope = await send(api, 'GET', `/accounts?page=${page}&per_page=${ACCOUNTS_PER_PAGE}`);
    const accounts = readAccounts(envelope.result);
    if (visit(accounts)) return;
    const last = envelope.totalPages !== null ? page >= envelope.totalPages : accounts.length < ACCOUNTS_PER_PAGE;
    if (last) return;
  }
}

/** Every account the token can reach, each once, from at most 20 pages. */
export async function listCloudflareAccounts(api: CloudflareApi): Promise<CloudflareAccount[]> {
  const all: CloudflareAccount[] = [];
  const seen = new Set<string>();
  await eachAccountPage(api, (accounts) => {
    for (const account of accounts) {
      if (seen.has(account.id)) continue;
      seen.add(account.id);
      all.push(account);
    }
    return false;
  });
  return all;
}

/** The account with this id among those the token can reach, or null. */
export async function findCloudflareAccount(api: CloudflareApi, accountId: string): Promise<CloudflareAccount | null> {
  let found: CloudflareAccount | null = null;
  await eachAccountPage(api, (accounts) => {
    found = accounts.find((account) => account.id === accountId) ?? null;
    return found !== null;
  });
  return found;
}

function readSubdomain(result: unknown): string {
  const subdomain = record(result)?.subdomain;
  if (typeof subdomain !== 'string' || !isValidWorkersSubdomain(subdomain)) throw unreadable(200);
  return subdomain;
}

/** The account's `<name>.workers.dev` name, or null when it has none yet. */
export async function getWorkersSubdomain(api: CloudflareApi, accountId: string): Promise<string | null> {
  let result: unknown;
  try {
    result = await call(api, 'GET', `/accounts/${segment(accountId)}/workers/subdomain`);
  } catch (error) {
    if (error instanceof CloudflareApiError && error.kind === 'not-found') return null;
    throw error;
  }
  if (record(result)?.subdomain === null) return null;
  return readSubdomain(result);
}

/** Registers `<name>.workers.dev` for the account. A taken name throws kind `conflict`. */
export async function createWorkersSubdomain(api: CloudflareApi, accountId: string, name: string): Promise<string> {
  if (!isValidWorkersSubdomain(name)) {
    throw new CloudflareApiError('other', 0, [], 'That workers.dev name is not valid.');
  }
  const result = await call(api, 'PUT', `/accounts/${segment(accountId)}/workers/subdomain`, {
    json: { subdomain: name },
  });
  return readSubdomain(result);
}

function isSubdomainChar(c: number): boolean {
  return (c >= 0x61 && c <= 0x7a) || (c >= 0x30 && c <= 0x39);
}

/** 1 to 63 of `a-z`, `0-9` and `-`, starting and ending with a letter or digit (the rule Wrangler checks). */
export function isValidWorkersSubdomain(name: string): boolean {
  if (name.length === 0 || name.length > 63) return false;
  if (!isSubdomainChar(name.charCodeAt(0)) || !isSubdomainChar(name.charCodeAt(name.length - 1))) return false;
  for (let i = 1; i < name.length - 1; i++) {
    const c = name.charCodeAt(i);
    if (!isSubdomainChar(c) && c !== 0x2d) return false;
  }
  return true;
}

export interface RelayUpload {
  accountId: string;
  scriptName: string;
  source: string;
  compatibilityDate: string;
  hostKeySha256: string;
  accessKeySha256: string;
  /** Only when the account has no such script: resending an applied migration fails (HTTP 412, code 10079). */
  withMigration: boolean;
}

/**
 * Uploads the relay as one ES module with all its bindings: an upload that leaves a secret out removes it.
 * https://developers.cloudflare.com/workers/configuration/multipart-upload-metadata/
 */
export async function uploadRelayScript(api: CloudflareApi, upload: RelayUpload): Promise<void> {
  const metadata = {
    main_module: RELAY_MODULE,
    compatibility_date: upload.compatibilityDate,
    bindings: [
      { type: 'durable_object_namespace', name: 'RELAY', class_name: RELAY_CLASS },
      { type: 'secret_text', name: 'HOST_KEY_SHA256', text: upload.hostKeySha256 },
      { type: 'secret_text', name: 'ACCESS_KEY_SHA256', text: upload.accessKeySha256 },
    ],
    ...(upload.withMigration ? { migrations: { new_tag: 'v1', new_sqlite_classes: [RELAY_CLASS] } } : {}),
  };
  const form = new FormData();
  // A plain field, as Wrangler sends it; the module part's name and filename both name `main_module`.
  form.set('metadata', JSON.stringify(metadata));
  form.set(RELAY_MODULE, new Blob([upload.source], { type: 'application/javascript+module' }), RELAY_MODULE);
  await call(api, 'PUT', `/accounts/${segment(upload.accountId)}/workers/scripts/${segment(upload.scriptName)}`, {
    form,
  });
}

/** Whether the account holds a Worker of this name; only a not-found answer says it does not, any other failure throws. */
export async function relayScriptExists(api: CloudflareApi, accountId: string, scriptName: string): Promise<boolean> {
  try {
    await call(api, 'GET', `/accounts/${segment(accountId)}/workers/scripts/${segment(scriptName)}/settings`);
    return true;
  } catch (error) {
    if (error instanceof CloudflareApiError && error.kind === 'not-found') return false;
    throw error;
  }
}

/** Serves the script on `<script>.<subdomain>.workers.dev`, without preview URLs. */
export async function enableScriptSubdomain(api: CloudflareApi, accountId: string, scriptName: string): Promise<void> {
  await call(api, 'POST', `/accounts/${segment(accountId)}/workers/scripts/${segment(scriptName)}/subdomain`, {
    json: { enabled: true, previews_enabled: false },
  });
}

/** Deletes the script and its Durable Object namespace (`force=true`). A script already gone is not an error. */
export async function deleteRelayScript(api: CloudflareApi, accountId: string, scriptName: string): Promise<void> {
  try {
    await call(api, 'DELETE', `/accounts/${segment(accountId)}/workers/scripts/${segment(scriptName)}?force=true`);
  } catch (error) {
    if (error instanceof CloudflareApiError && error.kind === 'not-found') return;
    throw error;
  }
}
