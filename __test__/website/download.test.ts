import { describe, expect, it } from 'vite-plus/test';

import { RELEASE, REPO } from '../../website/src/data/links.js';
import {
  type DownloadCache,
  type DownloadDeps,
  DownloadResolver,
  GITHUB_API,
  GITHUB_TTL_SECONDS,
  parseR2Tag,
  R2_ASSET_TTL_SECONDS,
  R2_BASE,
  R2_LATEST_URL,
  R2_TTL_SECONDS,
  r2AssetUrl,
  RETRY_MS,
} from '../../website/src/download/resolve.js';

const ORIGIN = 'https://portato.si';
const BASE_TIME = Date.UTC(2027, 0, 2, 12, 0, 0);

interface RecordedCall {
  url: string;
  method: string;
  headers: Record<string, string>;
  redirect?: RequestRedirect;
}

interface CacheEntry {
  body: string;
  status: number;
  headers: Record<string, string>;
  storedAt: number;
  maxAgeMs: number | null;
}

/** In-memory Workers Cache API mock that respects `Cache-Control: max-age=...` against a virtual clock. */
class MemoryCache implements DownloadCache {
  readonly entries = new Map<string, CacheEntry>();
  readonly puts: { url: string; cacheControl: string | null }[] = [];

  constructor(private readonly now: () => number) {}

  async match(request: Request): Promise<Response | undefined> {
    const entry = this.entries.get(request.url);
    if (!entry) return undefined;
    const elapsedMs = this.now() - entry.storedAt;
    if (entry.maxAgeMs !== null && elapsedMs >= entry.maxAgeMs) {
      this.entries.delete(request.url);
      return undefined;
    }
    const headers = new Headers(entry.headers);
    if (!headers.has('Age')) {
      headers.set('Age', String(Math.max(0, Math.floor(elapsedMs / 1000))));
    }
    return new Response(entry.body, { status: entry.status, headers });
  }

  async put(request: Request, response: Response): Promise<void> {
    const cacheControl = response.headers.get('Cache-Control');
    this.puts.push({ url: request.url, cacheControl });
    const match = cacheControl?.match(/max-age=(\d+)/);
    const maxAgeMs = match ? Number.parseInt(match[1], 10) * 1000 : null;
    const headers: Record<string, string> = {};
    response.headers.forEach((value, key) => {
      headers[key] = value;
    });
    this.entries.set(request.url, {
      body: await response.text(),
      status: response.status,
      headers,
      storedAt: this.now(),
      maxAgeMs,
    });
  }
}

function githubReleaseBody(tag: string, assets?: { name: string; state?: string }[]): Response {
  const version = tag.slice(1);
  const list = assets ?? [
    { name: `Portato-${version}-arm64.dmg`, state: 'uploaded' },
    { name: `Portato-${version}-linux-arm64.deb`, state: 'uploaded' },
    { name: `Portato-${version}-win32-arm64-setup.exe`, state: 'uploaded' },
  ];
  return new Response(JSON.stringify({ tag_name: tag, assets: list }), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

type FetchHandler = (url: string, init?: RequestInit) => Response | Promise<Response>;

function createHarness(
  handler: FetchHandler,
  options?: { now?: number; cache?: DownloadCache | null; githubToken?: string },
) {
  const clock = { now: options?.now ?? BASE_TIME };
  const cache = options && 'cache' in options ? options.cache : new MemoryCache(() => clock.now);
  const calls: RecordedCall[] = [];
  const resolver = new DownloadResolver();
  const deps: DownloadDeps = {
    fetch: async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const headers: Record<string, string> = {};
      new Headers(init?.headers).forEach((value, key) => {
        headers[key] = value;
      });
      calls.push({
        url,
        method: init?.method ?? 'GET',
        headers,
        redirect: init?.redirect,
      });
      return await handler(url, init);
    },
    openCache: async () => cache ?? null,
    now: () => clock.now,
    githubToken: options?.githubToken,
    timeoutSignal: () => new AbortController().signal,
  };
  return { clock, cache, calls, resolver, deps };
}

describe('parseR2Tag', () => {
  it('accepts strict stable semver tags and trims whitespace', () => {
    expect(parseR2Tag('v0.0.40')).toBe('v0.0.40');
    expect(parseR2Tag('v0.0.40\n')).toBe('v0.0.40');
    expect(parseR2Tag('  v1.2.3\r\n')).toBe('v1.2.3');
    expect(parseR2Tag('v0.0.0')).toBe('v0.0.0');
    expect(parseR2Tag('v10.20.300')).toBe('v10.20.300');
  });

  it('rejects empty, prerelease, build metadata, leading zeros, and path/query tricks', () => {
    for (const invalid of [
      '',
      '   \n',
      '0.0.40',
      'v01.0.0',
      'v0.01.0',
      'v0.0.01',
      'v0.0.40-rc.1',
      'v0.0.40-beta.0',
      'v0.0.40+build.1',
      'v0.0.40/extra',
      '../v0.0.40',
      'v0.0.40?foo=bar',
      'v0.0.40#hash',
      'v1.2',
      'v1.2.3.4',
      '<html>not found</html>',
    ]) {
      expect(parseR2Tag(invalid), `expected ${JSON.stringify(invalid)} to be rejected`).toBeNull();
    }
  });
});

describe('r2AssetUrl', () => {
  it('builds macOS and Linux R2 asset URLs from a tag', () => {
    expect(r2AssetUrl('v0.0.40', 'mac')).toBe(`${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`);
    expect(r2AssetUrl('v0.0.40', 'linux')).toBe(`${R2_BASE}/v0.0.40/Portato-0.0.40-linux-arm64.deb`);
  });
});

describe('DownloadResolver', () => {
  it('resolves macOS and Linux via R2 and caches tag and asset HEAD verification', async () => {
    let currentTag = 'v0.0.40';
    const { clock, calls, resolver, deps } = createHarness((url, init) => {
      if (url === R2_LATEST_URL) return new Response(`${currentTag}\n`, { status: 200 });
      if (url.startsWith(`${R2_BASE}/`) && init?.method === 'HEAD') return new Response(null, { status: 200 });
      throw new Error(`Unexpected fetch: ${init?.method ?? 'GET'} ${url}`);
    });

    const mac = await resolver.resolve('mac', ORIGIN, deps);
    expect(mac).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      `GET ${R2_LATEST_URL}`,
      `HEAD ${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
    ]);
    expect(calls[1].redirect).toBe('manual');

    // Linux arrives 20s later: reuses cached tag and only sends HEAD for the Linux .deb.
    clock.now += 20_000;
    const linux = await resolver.resolve('linux', ORIGIN, deps);
    expect(linux).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-linux-arm64.deb`,
      tag: 'v0.0.40',
    });
    expect(calls).toHaveLength(3);
    expect(calls[2].method).toBe('HEAD');
    expect(calls[2].url).toBe(`${R2_BASE}/v0.0.40/Portato-0.0.40-linux-arm64.deb`);

    // Within R2_TTL_SECONDS: both tag and asset HEAD are served from isolate memo (no network).
    clock.now = BASE_TIME + R2_TTL_SECONDS * 1000 - 1;
    await resolver.resolve('mac', ORIGIN, deps);
    await resolver.resolve('linux', ORIGIN, deps);
    expect(calls).toHaveLength(3);

    // After R2_TTL_SECONDS / R2_ASSET_TTL_SECONDS (60s): mac re-fetches /latest and re-verifies HEAD,
    // while linux HEAD (populated at +20s) stays cached until +80s.
    clock.now = BASE_TIME + R2_TTL_SECONDS * 1000;
    const macAgain = await resolver.resolve('mac', ORIGIN, deps);
    expect(macAgain.location).toBe(`${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`);
    expect(calls.slice(3).map((c) => `${c.method} ${c.url}`)).toEqual([
      `GET ${R2_LATEST_URL}`,
      `HEAD ${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
    ]);
    await resolver.resolve('linux', ORIGIN, deps);
    expect(calls).toHaveLength(5);

    // After +80s (R2_ASSET_TTL_SECONDS from linux's HEAD at +20s): linux re-verifies HEAD.
    clock.now = BASE_TIME + 20_000 + R2_ASSET_TTL_SECONDS * 1000;
    await resolver.resolve('linux', ORIGIN, deps);
    expect(calls.slice(5).map((c) => `${c.method} ${c.url}`)).toEqual([
      `HEAD ${R2_BASE}/v0.0.40/Portato-0.0.40-linux-arm64.deb`,
    ]);

    // When /latest advances to a new version, it immediately verifies and redirects to the new tag.
    currentTag = 'v0.0.41';
    clock.now = BASE_TIME + R2_TTL_SECONDS * 1000 * 2;
    const updated = await resolver.resolve('mac', ORIGIN, deps);
    expect(updated).toEqual({
      location: `${R2_BASE}/v0.0.41/Portato-0.0.41-arm64.dmg`,
      tag: 'v0.0.41',
    });
  });

  it('prunes isolate r2AssetMemo cleanly when more than 16 live entries accumulate', async () => {
    let minor = 1;
    // Serve r2-latest from Cache API with 1s remaining so we can cycle 9 tags inside a single 60s asset TTL window.
    const cache: DownloadCache = {
      match: async (request) => {
        if (request.url === `${ORIGIN}/__download/r2-latest`) {
          return new Response(`v0.${minor}.0`, { status: 200, headers: { Age: String(R2_TTL_SECONDS - 1) } });
        }
        return undefined;
      },
      put: async () => {},
    };
    const { clock, calls, resolver, deps } = createHarness(
      (url, init) => {
        if (url.startsWith(`${R2_BASE}/`) && init?.method === 'HEAD') return new Response(null, { status: 200 });
        throw new Error(`Unexpected fetch: ${url}`);
      },
      { cache },
    );

    // Populate 18 live (tag, os) entries across 9 tags within 9 seconds (< R2_ASSET_TTL_SECONDS).
    for (let i = 1; i <= 9; i++) {
      minor = i;
      clock.now += 1000;
      const mac = await resolver.resolve('mac', ORIGIN, deps);
      const linux = await resolver.resolve('linux', ORIGIN, deps);
      expect(mac.tag).toBe(`v0.${i}.0`);
      expect(linux.tag).toBe(`v0.${i}.0`);
    }

    // Revisit tag v0.1.0 (still within 60s, but evicted as oldest once size exceeded 16): HEAD must be re-fetched.
    minor = 1;
    clock.now += 1000;
    const before = calls.length;
    await resolver.resolve('mac', ORIGIN, deps);
    expect(calls.slice(before).map((c) => `${c.method} ${c.url}`)).toEqual([
      `HEAD ${R2_BASE}/v0.1.0/Portato-0.1.0-arm64.dmg`,
    ]);
  });

  it('fails over to GitHub within 60s when a previously verified R2 installer disappears (404)', async () => {
    let installerPresent = true;
    const { clock, resolver, deps } = createHarness((url, init) => {
      if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
      if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
        return new Response(null, { status: installerPresent ? 200 : 404 });
      }
      if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const initial = await resolver.resolve('mac', ORIGIN, deps);
    expect(initial).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });

    // Installer disappears from R2 while portato/latest remains readable.
    installerPresent = false;
    clock.now = BASE_TIME + R2_ASSET_TTL_SECONDS * 1000 - 1;
    expect((await resolver.resolve('mac', ORIGIN, deps)).location).toBe(`${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`);

    // Once the 60s R2_ASSET_TTL_SECONDS window elapses, HEAD returns 404 and traffic fails over to GitHub.
    clock.now = BASE_TIME + R2_ASSET_TTL_SECONDS * 1000;
    const failover = await resolver.resolve('mac', ORIGIN, deps);
    expect(failover).toEqual({
      location: `${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });
  });

  it('rejects malformed or prerelease R2 latest tags and falls back to GitHub', async () => {
    for (const badBody of ['v0.0.40-rc.1\n', '../v0.0.40', '', 'v0.0.40?x=1']) {
      const { resolver, deps, calls } = createHarness((url) => {
        if (url === R2_LATEST_URL) return new Response(badBody, { status: 200 });
        if (url === GITHUB_API) return githubReleaseBody('v0.0.39');
        throw new Error(`Unexpected fetch: ${url}`);
      });

      const result = await resolver.resolve('mac', ORIGIN, deps);
      expect(result).toEqual({
        location: `${REPO}/releases/download/v0.0.39/Portato-0.0.39-arm64.dmg`,
        tag: 'v0.0.39',
      });
      expect(calls.some((c) => c.method === 'HEAD' && c.url.startsWith(R2_BASE))).toBe(false);
    }
  });

  it('falls back to GitHub on R2 latest 404, 503, and network errors without serving stale R2 memo', async () => {
    type R2Mode = 'ok' | '404' | '503' | 'network' | 'recovered';
    let mode: R2Mode = 'ok';

    const { clock, calls, resolver, deps } = createHarness((url, init) => {
      if (url === R2_LATEST_URL) {
        if (mode === 'ok') return new Response('v0.0.39\n', { status: 200 });
        if (mode === '404') return new Response('Not Found', { status: 404 });
        if (mode === '503') return new Response('Service Unavailable', { status: 503 });
        if (mode === 'network') throw new TypeError('fetch failed');
        return new Response('v0.0.40\n', { status: 200 });
      }
      if (url.startsWith(`${R2_BASE}/`) && init?.method === 'HEAD') return new Response(null, { status: 200 });
      if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
      throw new Error(`Unexpected fetch: ${url}`);
    });

    // Warm R2 memo with v0.0.39.
    const first = await resolver.resolve('mac', ORIGIN, deps);
    expect(first.location).toBe(`${R2_BASE}/v0.0.39/Portato-0.0.39-arm64.dmg`);

    // Expire R2 memo, then simulate R2 503 outage: MUST NOT serve stale v0.0.39 R2 memo.
    clock.now += R2_TTL_SECONDS * 1000;
    mode = '503';
    const duringOutage = await resolver.resolve('mac', ORIGIN, deps);
    expect(duringOutage).toEqual({
      location: `${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });

    // Within RETRY_MS: R2 is backed off (no R2 requests at all).
    const callsBeforeBackoff = calls.length;
    clock.now += RETRY_MS - 1;
    const duringBackoff = await resolver.resolve('mac', ORIGIN, deps);
    expect(duringBackoff.location).toBe(`${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`);
    expect(calls.slice(callsBeforeBackoff).some((c) => c.url.startsWith(R2_BASE))).toBe(false);

    // After RETRY_MS: R2 is retried (test 404 then network error, then recovery).
    clock.now += 1;
    mode = '404';
    const on404 = await resolver.resolve('mac', ORIGIN, deps);
    expect(on404.location).toBe(`${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`);

    clock.now += RETRY_MS;
    mode = 'network';
    const onNetwork = await resolver.resolve('mac', ORIGIN, deps);
    expect(onNetwork.location).toBe(`${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`);

    // After RETRY_MS, R2 recovers to v0.0.40.
    clock.now += RETRY_MS;
    mode = 'recovered';
    const recovered = await resolver.resolve('mac', ORIGIN, deps);
    expect(recovered).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });
  });

  it('does not trigger spurious backoff when clock starts at 0', async () => {
    const { resolver, deps, calls } = createHarness(
      (url, init) => {
        if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
        if (url.startsWith(`${R2_BASE}/`) && init?.method === 'HEAD') return new Response(null, { status: 200 });
        if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
        throw new Error(`Unexpected fetch: ${url}`);
      },
      { now: 0 },
    );

    const mac = await resolver.resolve('mac', ORIGIN, deps);
    const win = await resolver.resolve('windows', ORIGIN, deps);
    expect(mac.location).toBe(`${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`);
    expect(win.location).toBe(`${REPO}/releases/download/v0.0.40/Portato-0.0.40-win32-arm64-setup.exe`);
    expect(calls.map((c) => c.url)).toEqual([R2_LATEST_URL, `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`, GITHUB_API]);
  });

  it('handles partial R2 mirror: macOS uses R2 while missing Linux asset falls back to GitHub', async () => {
    let linuxUploaded = false;
    const { clock, cache, calls, resolver, deps } = createHarness((url, init) => {
      if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
      if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
        return new Response(null, { status: 200 });
      }
      if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-linux-arm64.deb` && init?.method === 'HEAD') {
        return new Response(null, { status: linuxUploaded ? 200 : 404 });
      }
      if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const mac = await resolver.resolve('mac', ORIGIN, deps);
    const linux = await resolver.resolve('linux', ORIGIN, deps);
    expect(mac).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });
    expect(linux).toEqual({
      location: `${REPO}/releases/download/v0.0.40/Portato-0.0.40-linux-arm64.deb`,
      tag: 'v0.0.40',
    });

    // Negative result must NOT be cached in Cache API.
    const memCache = cache as MemoryCache;
    expect(memCache.entries.has(`${ORIGIN}/__download/r2-asset/v0.0.40/mac`)).toBe(true);
    expect(memCache.entries.has(`${ORIGIN}/__download/r2-asset/v0.0.40/linux`)).toBe(false);

    // Within RETRY_MS, Linux negative result is memoized in isolate (no repeated HEAD).
    const before = calls.length;
    clock.now += RETRY_MS - 1;
    await resolver.resolve('linux', ORIGIN, deps);
    expect(calls.slice(before).some((c) => c.method === 'HEAD')).toBe(false);

    // After RETRY_MS, once Linux .deb appears on R2, Linux switches over to R2.
    linuxUploaded = true;
    clock.now += 1;
    const linuxRecovered = await resolver.resolve('linux', ORIGIN, deps);
    expect(linuxRecovered).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-linux-arm64.deb`,
      tag: 'v0.0.40',
    });
    expect(memCache.entries.has(`${ORIGIN}/__download/r2-asset/v0.0.40/linux`)).toBe(true);
  });

  it('caches R2 asset HEAD 5xx and network errors negatively in isolate only and falls back to GitHub', async () => {
    let headMode: '503' | 'network' | 'ok' = '503';
    const { clock, cache, calls, resolver, deps } = createHarness((url, init) => {
      if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
      if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
        if (headMode === '503') return new Response(null, { status: 503 });
        if (headMode === 'network') throw new TypeError('connection reset');
        return new Response(null, { status: 200 });
      }
      if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const on503 = await resolver.resolve('mac', ORIGIN, deps);
    expect(on503.location).toBe(`${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`);
    expect((cache as MemoryCache).entries.has(`${ORIGIN}/__download/r2-asset/v0.0.40/mac`)).toBe(false);

    // Backed off within RETRY_MS: no HEAD stall on subsequent clicks.
    const callsAfter503 = calls.length;
    clock.now += 10_000;
    await resolver.resolve('mac', ORIGIN, deps);
    expect(calls.slice(callsAfter503).some((c) => c.method === 'HEAD')).toBe(false);

    // After RETRY_MS, try network failure, then recovery.
    clock.now = BASE_TIME + RETRY_MS;
    headMode = 'network';
    const onNetwork = await resolver.resolve('mac', ORIGIN, deps);
    expect(onNetwork.location).toBe(`${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`);
    expect((cache as MemoryCache).entries.has(`${ORIGIN}/__download/r2-asset/v0.0.40/mac`)).toBe(false);

    clock.now += RETRY_MS;
    headMode = 'ok';
    const recovered = await resolver.resolve('mac', ORIGIN, deps);
    expect(recovered.location).toBe(`${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`);
  });

  it('always routes Windows directly to GitHub Releases and never queries dl.portato.si', async () => {
    const { calls, resolver, deps } = createHarness(
      (url) => {
        if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
        throw new Error(`Unexpected fetch: ${url}`);
      },
      { githubToken: 'ghp_test_token' },
    );

    const win = await resolver.resolve('windows', ORIGIN, deps);
    expect(win).toEqual({
      location: `${REPO}/releases/download/v0.0.40/Portato-0.0.40-win32-arm64-setup.exe`,
      tag: 'v0.0.40',
    });
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe(GITHUB_API);
    expect(calls[0].headers.authorization).toBe('Bearer ghp_test_token');
    expect(calls.some((c) => c.url.includes('dl.portato.si'))).toBe(false);
  });

  it('returns the releases page for os === null without calling R2, GitHub, or cache', async () => {
    let cacheOpened = false;
    const { calls, resolver, deps } = createHarness(() => {
      throw new Error('fetch must not be called');
    });
    deps.openCache = async () => {
      cacheOpened = true;
      return null;
    };

    const result = await resolver.resolve(null, ORIGIN, deps);
    expect(result).toEqual({ location: RELEASE, tag: null });
    expect(calls).toHaveLength(0);
    expect(cacheOpened).toBe(false);
  });

  it('follows the full GitHub fallback chain: API -> stale memo -> redirect -> RELEASE page', async () => {
    // 1. API succeeds -> populates stale-capable memo; after TTL, API fails -> serves stale memo.
    let apiOk = true;
    const h1 = createHarness((url) => {
      if (url === GITHUB_API) {
        return apiOk
          ? githubReleaseBody('v0.0.38', [
              { name: 'Portato-0.0.38-win32-arm64-setup.exe', state: 'starter' },
              { name: 'Portato-0.0.38-win32-arm64-setup.exe', state: 'uploaded' },
            ])
          : new Response('rate limited', { status: 403 });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    const first = await h1.resolver.resolve('windows', ORIGIN, h1.deps);
    expect(first).toEqual({
      location: `${REPO}/releases/download/v0.0.38/Portato-0.0.38-win32-arm64-setup.exe`,
      tag: 'v0.0.38',
    });

    apiOk = false;
    h1.clock.now += GITHUB_TTL_SECONDS * 1000;
    const stale = await h1.resolver.resolve('windows', ORIGIN, h1.deps);
    expect(stale).toEqual({
      location: `${REPO}/releases/download/v0.0.38/Portato-0.0.38-win32-arm64-setup.exe`,
      tag: 'v0.0.38',
    });

    // 2. Cold isolate + API 403 -> falls back to RELEASE HEAD redirect.
    const h2 = createHarness((url, init) => {
      if (url === GITHUB_API) return new Response('rate limited', { status: 403 });
      if (url === RELEASE && init?.method === 'HEAD') {
        return new Response(null, {
          status: 302,
          headers: { Location: `${REPO}/releases/tag/v0.0.40` },
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    const fromRedirect = await h2.resolver.resolve('windows', ORIGIN, h2.deps);
    expect(fromRedirect).toEqual({
      location: `${REPO}/releases/download/v0.0.40/Portato-0.0.40-win32-arm64-setup.exe`,
      tag: 'v0.0.40',
    });

    // 3. Cold isolate + API fails + redirect fails -> falls back to RELEASE page.
    const h3 = createHarness((url) => {
      if (url === GITHUB_API) return new Response('error', { status: 500 });
      if (url === RELEASE) return new Response(null, { status: 500 });
      throw new Error(`Unexpected fetch: ${url}`);
    });
    const fallbackPage = await h3.resolver.resolve('windows', ORIGIN, h3.deps);
    expect(fallbackPage).toEqual({ location: RELEASE, tag: null });

    // 4. API succeeds but requested OS asset is missing -> falls back to RELEASE page.
    const h4 = createHarness((url) => {
      if (url === GITHUB_API) {
        return githubReleaseBody('v0.0.40', [{ name: 'Portato-0.0.40-arm64.dmg', state: 'uploaded' }]);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    const missingAsset = await h4.resolver.resolve('windows', ORIGIN, h4.deps);
    expect(missingAsset).toEqual({ location: RELEASE, tag: null });
  });

  it('shares R2 latest, R2 asset verification, and GitHub release through the Workers Cache API', async () => {
    const clock = { now: BASE_TIME };
    const sharedCache = new MemoryCache(() => clock.now);

    // Warm isolate 1 populates R2 latest, R2 asset, and GitHub cache entries.
    const warm = createHarness(
      (url, init) => {
        if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
        if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
          return new Response(null, { status: 200 });
        }
        if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
        throw new Error(`Unexpected fetch: ${url}`);
      },
      { now: clock.now, cache: sharedCache },
    );
    warm.deps.now = () => clock.now;

    await warm.resolver.resolve('mac', ORIGIN, warm.deps);
    await warm.resolver.resolve('windows', ORIGIN, warm.deps);

    expect(sharedCache.puts).toEqual([
      { url: `${ORIGIN}/__download/r2-latest`, cacheControl: `max-age=${R2_TTL_SECONDS}` },
      { url: `${ORIGIN}/__download/r2-asset/v0.0.40/mac`, cacheControl: `max-age=${R2_ASSET_TTL_SECONDS}` },
      { url: `${ORIGIN}/__download/latest-release`, cacheControl: `max-age=${GITHUB_TTL_SECONDS}` },
    ]);

    // Cold isolate 2 (new DownloadResolver) after 25s hits Cache API for all three with zero fetches.
    clock.now += 25_000;
    const cold = createHarness(
      (url) => {
        throw new Error(`Cold isolate should have hit Cache API instead of fetching ${url}`);
      },
      { now: clock.now, cache: sharedCache },
    );
    cold.deps.now = () => clock.now;

    expect(await cold.resolver.resolve('mac', ORIGIN, cold.deps)).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });
    expect(await cold.resolver.resolve('windows', ORIGIN, cold.deps)).toEqual({
      location: `${REPO}/releases/download/v0.0.40/Portato-0.0.40-win32-arm64-setup.exe`,
      tag: 'v0.0.40',
    });
    expect(cold.calls).toHaveLength(0);

    // Because sharedCache reported Age=25 on both r2-latest and r2-asset, cold isolate's memos expire at
    // BASE_TIME + 60s (35s later), not BASE_TIME + 85s!
    clock.now = BASE_TIME + R2_TTL_SECONDS * 1000;
    const refetched: string[] = [];
    const coldDepsAfterExpiry: DownloadDeps = {
      ...cold.deps,
      fetch: async (input, init) => {
        const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
        refetched.push(`${init?.method ?? 'GET'} ${url}`);
        if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
        if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
          return new Response(null, { status: 200 });
        }
        throw new Error(`Unexpected fetch: ${url}`);
      },
    };
    await cold.resolver.resolve('mac', ORIGIN, coldDepsAfterExpiry);
    expect(refetched).toEqual([`GET ${R2_LATEST_URL}`, `HEAD ${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`]);
  });

  it('respects Age on shared-cache R2 asset hits and treats Age >= TTL as expired', async () => {
    let assetCacheAge = 45;
    let headStatus = 404;
    const cache: DownloadCache = {
      match: async (request) => {
        if (request.url === `${ORIGIN}/__download/r2-latest`) {
          return new Response('v0.0.40', { status: 200, headers: { Age: '0' } });
        }
        if (request.url === `${ORIGIN}/__download/r2-asset/v0.0.40/mac`) {
          return new Response('ok', { status: 200, headers: { Age: String(assetCacheAge) } });
        }
        return undefined;
      },
      put: async () => {},
    };
    const { clock, calls, resolver, deps } = createHarness(
      (url, init) => {
        if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
          return new Response(null, { status: headStatus });
        }
        if (url === GITHUB_API) return githubReleaseBody('v0.0.40');
        throw new Error(`Unexpected fetch: ${init?.method ?? 'GET'} ${url}`);
      },
      { cache },
    );

    // At t=0, Age: 45 leaves 15s remaining -> cache hit without HEAD.
    const hit = await resolver.resolve('mac', ORIGIN, deps);
    expect(hit).toEqual({ location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`, tag: 'v0.0.40' });
    expect(calls).toHaveLength(0);

    // At t=14.999s, still within the remaining 15s isolate memo (0 fetches).
    clock.now = BASE_TIME + 14_999;
    await resolver.resolve('mac', ORIGIN, deps);
    expect(calls).toHaveLength(0);

    // At t=15s, isolate memo expires; cache now reports Age: 60 (expired!) -> re-checks HEAD upstream and fails over.
    clock.now = BASE_TIME + 15_000;
    assetCacheAge = R2_ASSET_TTL_SECONDS;
    const afterExpiry = await resolver.resolve('mac', ORIGIN, deps);
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      `HEAD ${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      `GET ${GITHUB_API}`,
    ]);
    expect(afterExpiry).toEqual({
      location: `${REPO}/releases/download/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });

    // Also verify a fresh isolate immediately ignores an Age >= R2_ASSET_TTL_SECONDS asset hit and re-checks HEAD.
    headStatus = 200;
    const fresh = new DownloadResolver();
    const callsBefore = calls.length;
    const rechecked = await fresh.resolve('mac', ORIGIN, deps);
    expect(rechecked).toEqual({ location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`, tag: 'v0.0.40' });
    expect(calls.slice(callsBefore).map((c) => `${c.method} ${c.url}`)).toEqual([
      `HEAD ${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
    ]);
  });

  it('treats a shared-cache R2 latest hit with Age >= R2_TTL_SECONDS as expired and refetches', async () => {
    const cache: DownloadCache = {
      match: async (request) => {
        if (request.url === `${ORIGIN}/__download/r2-latest`) {
          return new Response('v0.0.39', { status: 200, headers: { Age: String(R2_TTL_SECONDS) } });
        }
        return undefined;
      },
      put: async () => {},
    };
    const { calls, resolver, deps } = createHarness(
      (url, init) => {
        if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
        if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
          return new Response(null, { status: 200 });
        }
        throw new Error(`Unexpected fetch: ${url}`);
      },
      { cache },
    );

    const result = await resolver.resolve('mac', ORIGIN, deps);
    expect(result).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      `GET ${R2_LATEST_URL}`,
      `HEAD ${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
    ]);
  });

  it('degrades gracefully when openCache throws or returns null', async () => {
    const { resolver, deps } = createHarness((url, init) => {
      if (url === R2_LATEST_URL) return new Response('v0.0.40\n', { status: 200 });
      if (url === `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg` && init?.method === 'HEAD') {
        return new Response(null, { status: 200 });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    deps.openCache = async () => {
      throw new Error('caches unavailable');
    };

    const result = await resolver.resolve('mac', ORIGIN, deps);
    expect(result).toEqual({
      location: `${R2_BASE}/v0.0.40/Portato-0.0.40-arm64.dmg`,
      tag: 'v0.0.40',
    });
  });
});
