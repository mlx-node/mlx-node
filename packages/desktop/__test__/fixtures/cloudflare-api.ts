/**
 * A stand-in for the parts of Cloudflare's REST API and OAuth endpoints the relay setup calls. It keeps one account
 * with an optional workers.dev name and the scripts uploaded to it, and records every call.
 */

import {
  CLOUDFLARE_REVOKE_ENDPOINT,
  CLOUDFLARE_TOKEN_ENDPOINT,
} from '../../src/remote/cloudflare/oauth.js';

// The relay harness swaps the global Response for one that allows status 101 while it runs.
const NodeResponse = globalThis.Response;

export const FAKE_API_BASE = 'https://api.test/client/v4';
export const FAKE_ACCOUNT = { id: 'acc0123', name: "Alice's account" };

export interface FakeUpload {
  scriptName: string;
  withMigration: boolean;
  hostKeySha256: string;
  accessKeySha256: string;
  compatibilityDate: string;
  source: string;
}

export interface FakeCall {
  method: string;
  /** Path after the API base, or the OAuth endpoint URL. */
  path: string;
  authorization: string | null;
  form: URLSearchParams | null;
}

export interface FakeCloudflare {
  fetch: typeof fetch;
  calls: FakeCall[];
  uploads: FakeUpload[];
  subdomain: string | null;
  takenSubdomains: Set<string>;
  /** Scripts in the account, by name; true when their Durable Object migration is applied. */
  scripts: Map<string, boolean>;
  enabled: Set<string>;
  /** Accounts the token also sees, listed before its own; only its own holds Workers. */
  moreAccounts: Array<{ id: string; name: string }>;
  /** Answers the next call whose `METHOD path` starts with `prefix` with this status and error codes. */
  failNext(prefix: string, status: number, codes: number[]): void;
  /** The next call whose `METHOD path` starts with `prefix` gets no answer: `fetch` throws, as when offline. */
  dropNext(prefix: string): void;
  /** The next call whose `METHOD path` starts with `prefix` is carried out, then its answer is lost: `fetch` throws. */
  loseAnswerNext(prefix: string): void;
  /** The next call whose `METHOD path` starts with `prefix` is carried out, then answered with HTTP 200 and no JSON. */
  unreadableAnswerNext(prefix: string): void;
  /** The token endpoint answers its next call with HTTP 400 and this OAuth `error`. */
  failNextToken(error: string): void;
  /** Holds the next call whose `METHOD path` starts with `prefix` until `release()`; `reached` settles when it arrives. */
  holdNext(prefix: string): { reached: Promise<void>; release: () => void };
  /** Runs before an upload is answered; a test points its relay at the new key hashes here. */
  onUpload: ((upload: FakeUpload) => void | Promise<void>) | null;
  /** What the token endpoint answers next (a code exchange or a refresh). */
  tokens: { access_token: string; refresh_token?: string; expires_in?: number };
}

function envelope(result: unknown, resultInfo?: Record<string, number>): Response {
  const info = resultInfo !== undefined ? { result_info: resultInfo } : {};
  const body = { success: true, errors: [], messages: [], result, ...info };
  return new NodeResponse(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
}

function failure(status: number, codes: number[]): Response {
  return new NodeResponse(
    JSON.stringify({ success: false, errors: codes.map((code) => ({ code, message: `error ${code}` })), result: null }),
    { status, headers: { 'content-type': 'application/json' } },
  );
}

function headerOf(init: RequestInit | undefined, name: string): string | null {
  const headers = init?.headers;
  if (headers === undefined) return null;
  if (headers instanceof Headers) return headers.get(name);
  if (Array.isArray(headers)) return headers.find(([key]) => key.toLowerCase() === name.toLowerCase())?.[1] ?? null;
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() === name.toLowerCase()) return value;
  }
  return null;
}

interface UploadMetadata {
  compatibility_date: string;
  bindings: Array<{ type: string; name: string; text?: string }>;
  migrations?: unknown;
}

export function createFakeCloudflare(owned: { id: string; name: string } = FAKE_ACCOUNT): FakeCloudflare {
  const failures: Array<{ prefix: string; status: number; codes: number[] }> = [];
  const drops: string[] = [];
  const losses: string[] = [];
  const unreadable: string[] = [];
  const tokenErrors: string[] = [];
  const holds: Array<{ prefix: string; arrive: () => void; released: Promise<void> }> = [];

  const respond = async (
    url: string,
    method: string,
    path: string,
    key: string,
    init: RequestInit | undefined,
  ): Promise<Response> => {
    const holdAt = holds.findIndex((entry) => key.startsWith(entry.prefix));
    if (holdAt !== -1) {
      const [hold] = holds.splice(holdAt, 1);
      hold!.arrive();
      await hold!.released;
    }
    const dropAt = drops.findIndex((prefix) => key.startsWith(prefix));
    if (dropAt !== -1) {
      drops.splice(dropAt, 1);
      throw new TypeError('fetch failed');
    }
    const failAt = failures.findIndex((entry) => key.startsWith(entry.prefix));
    if (failAt !== -1) {
      const [entry] = failures.splice(failAt, 1);
      return failure(entry!.status, entry!.codes);
    }

    if (url === CLOUDFLARE_TOKEN_ENDPOINT) {
      const error = tokenErrors.shift();
      if (error !== undefined) return new NodeResponse(JSON.stringify({ error }), { status: 400 });
      return new NodeResponse(JSON.stringify({ token_type: 'bearer', ...fake.tokens }), { status: 200 });
    }
    if (url === CLOUDFLARE_REVOKE_ENDPOINT) return new NodeResponse('', { status: 200 });
    if (!url.startsWith(FAKE_API_BASE)) return new NodeResponse('not here', { status: 404 });

    const account = `/accounts/${owned.id}`;
    if (method === 'GET' && path.startsWith('/accounts?')) {
      const query = new URLSearchParams(path.slice('/accounts?'.length));
      const perPage = Number(query.get('per_page') ?? '20');
      const page = Number(query.get('page') ?? '1');
      const all = [...fake.moreAccounts, owned];
      const listed = all.slice((page - 1) * perPage, page * perPage);
      return envelope(listed, {
        page,
        per_page: perPage,
        count: listed.length,
        total_count: all.length,
        total_pages: Math.ceil(all.length / perPage),
      });
    }
    if (path === `${account}/workers/subdomain`) {
      if (method === 'GET') {
        return fake.subdomain === null ? failure(404, [10007]) : envelope({ subdomain: fake.subdomain });
      }
      if (method === 'PUT') {
        const name = (JSON.parse(init?.body as string) as { subdomain: string }).subdomain;
        if (fake.takenSubdomains.has(name)) return failure(400, [10031]);
        fake.subdomain = name;
        return envelope({ subdomain: name });
      }
    }
    const scriptsPrefix = `${account}/workers/scripts/`;
    if (path.startsWith(scriptsPrefix)) {
      const rest = path.slice(scriptsPrefix.length);
      const query = rest.indexOf('?');
      const tail = query === -1 ? rest : rest.slice(0, query);
      const slash = tail.indexOf('/');
      const scriptName = slash === -1 ? tail : tail.slice(0, slash);
      const sub = slash === -1 ? '' : tail.slice(slash + 1);
      if (method === 'PUT' && sub === '') {
        const body = init?.body as FormData;
        const metadata = JSON.parse(body.get('metadata') as string) as UploadMetadata;
        const secret = (name: string): string => metadata.bindings.find((b) => b.name === name)?.text ?? '';
        const module = body.get('relay.mjs') as Blob;
        const upload: FakeUpload = {
          scriptName,
          withMigration: metadata.migrations !== undefined,
          hostKeySha256: secret('HOST_KEY_SHA256'),
          accessKeySha256: secret('ACCESS_KEY_SHA256'),
          compatibilityDate: metadata.compatibility_date,
          source: await module.text(),
        };
        if (upload.withMigration && fake.scripts.get(scriptName) === true) return failure(412, [10079]);
        // Cloudflare refuses a binding to a Durable Object class no migration created.
        if (!upload.withMigration && fake.scripts.get(scriptName) !== true) return failure(400, [10061]);
        fake.uploads.push(upload);
        fake.scripts.set(scriptName, upload.withMigration || fake.scripts.get(scriptName) === true);
        await fake.onUpload?.(upload);
        return envelope({ id: scriptName });
      }
      if (method === 'GET' && sub === 'settings') {
        return fake.scripts.has(scriptName) ? envelope({ bindings: [] }) : failure(404, [10007]);
      }
      if (method === 'POST' && sub === 'subdomain') {
        fake.enabled.add(scriptName);
        return envelope({ enabled: true });
      }
      if (method === 'DELETE' && sub === '') {
        if (!fake.scripts.delete(scriptName)) return failure(404, [10007]);
        fake.enabled.delete(scriptName);
        return envelope(null);
      }
    }
    return failure(400, [10999]);
  };

  const fake: FakeCloudflare = {
    calls: [],
    uploads: [],
    subdomain: null,
    takenSubdomains: new Set(),
    scripts: new Map(),
    enabled: new Set(),
    moreAccounts: [],
    onUpload: null,
    tokens: { access_token: 'oauth-access-1', refresh_token: 'oauth-refresh-1', expires_in: 3600 },
    failNext(prefix, status, codes) {
      failures.push({ prefix, status, codes });
    },
    dropNext(prefix) {
      drops.push(prefix);
    },
    loseAnswerNext(prefix) {
      losses.push(prefix);
    },
    unreadableAnswerNext(prefix) {
      unreadable.push(prefix);
    },
    failNextToken(error) {
      tokenErrors.push(error);
    },
    holdNext(prefix) {
      let arrive!: () => void;
      let release!: () => void;
      const reached = new Promise<void>((resolve) => (arrive = resolve));
      const released = new Promise<void>((resolve) => (release = resolve));
      holds.push({ prefix, arrive, released });
      return { reached, release };
    },
    fetch: async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      const method = init?.method ?? 'GET';
      const isOAuth = url === CLOUDFLARE_TOKEN_ENDPOINT || url === CLOUDFLARE_REVOKE_ENDPOINT;
      const path = isOAuth ? url : url.slice(FAKE_API_BASE.length);
      const form = isOAuth && typeof init?.body === 'string' ? new URLSearchParams(init.body) : null;
      fake.calls.push({ method, path, authorization: headerOf(init, 'authorization'), form });

      const key = `${method} ${path}`;
      const loseAt = losses.findIndex((prefix) => key.startsWith(prefix));
      if (loseAt !== -1) losses.splice(loseAt, 1);
      const unreadableAt = unreadable.findIndex((prefix) => key.startsWith(prefix));
      if (unreadableAt !== -1) unreadable.splice(unreadableAt, 1);
      const response = await respond(url, method, path, key, init);
      if (loseAt !== -1) throw new TypeError('fetch failed');
      if (unreadableAt !== -1) return new NodeResponse('<html>upstream reset</html>', { status: 200 });
      return response;
    },
  };
  return fake;
}
