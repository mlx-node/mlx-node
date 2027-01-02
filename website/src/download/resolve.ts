import { ASSET_SUFFIX, assetFor, type Os } from '../../routes/_pick';
import { RELEASE, REPO } from '../data/links';

export const R2_BASE = 'https://dl.portato.si/portato';
export const R2_LATEST_URL = `${R2_BASE}/latest`;
export const GITHUB_API = 'https://api.github.com/repos/mlx-node/mlx-node/releases/latest';

/** Short TTL so new R2 releases go live within a minute. */
export const R2_TTL_SECONDS = 60;
/** Short TTL so a disappearing R2 installer fails over to GitHub within a minute. */
export const R2_ASSET_TTL_SECONDS = 60;
export const GITHUB_TTL_SECONDS = 600;
/** After a failed upstream call, wait this long before trying again. */
export const RETRY_MS = 60_000;
export const CACHE_NAME = 'portato-download';

const FETCH_TIMEOUT_MS = 5000;
const USER_AGENT = 'portato-site-download';
const MAX_R2_ASSET_MEMO = 16;
const SEMVER_TAG = /^v(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$/;

export type R2Os = 'mac' | 'linux';

/** The part of the Workers Cache API that download resolution uses. */
export interface DownloadCache {
  match(request: Request): Promise<Response | undefined>;
  put(request: Request, response: Response): Promise<void>;
}

export interface DownloadDeps {
  fetch: (input: string | URL | Request, init?: RequestInit) => Promise<Response>;
  openCache: () => Promise<DownloadCache | null>;
  now: () => number;
  githubToken?: string;
  timeoutSignal?: (ms: number) => AbortSignal;
}

export interface ResolveResult {
  location: string;
  tag: string | null;
}

interface Release {
  tag: string;
  names: string[];
}

/** Validates a release tag read from `portato/latest`: strict stable `vMAJOR.MINOR.PATCH` only. */
export function parseR2Tag(raw: string): string | null {
  const tag = raw.trim();
  return SEMVER_TAG.test(tag) ? tag : null;
}

/** Builds the immutable R2 asset URL for a validated `vMAJOR.MINOR.PATCH` tag and macOS/Linux target. */
export function r2AssetUrl(tag: string, os: R2Os): string {
  const version = tag.slice(1);
  const name = `Portato-${version}${ASSET_SUFFIX[os]}`;
  return `${R2_BASE}/${encodeURIComponent(tag)}/${encodeURIComponent(name)}`;
}

function parseRelease(body: unknown): Release | null {
  if (typeof body !== 'object' || body === null) return null;
  const { tag_name: tag, assets } = body as { tag_name?: unknown; assets?: unknown };
  if (typeof tag !== 'string' || tag === '' || !Array.isArray(assets)) return null;
  const names: string[] = [];
  for (const asset of assets) {
    if (typeof asset !== 'object' || asset === null) continue;
    const { name, state } = asset as { name?: unknown; state?: unknown };
    if (typeof name === 'string' && state === 'uploaded') names.push(name);
  }
  return { tag, names };
}

function timeoutSignal(deps: DownloadDeps): AbortSignal {
  return deps.timeoutSignal ? deps.timeoutSignal(FETCH_TIMEOUT_MS) : AbortSignal.timeout(FETCH_TIMEOUT_MS);
}

function remainingCacheMs(response: Response, ttlSeconds: number): number {
  const age = Number.parseInt(response.headers.get('Age') ?? '', 10);
  if (Number.isFinite(age) && age >= 0) return Math.max(0, ttlSeconds - age) * 1000;
  return ttlSeconds * 1000;
}

async function safeOpenCache(deps: DownloadDeps): Promise<DownloadCache | null> {
  try {
    return await deps.openCache();
  } catch {
    return null;
  }
}

/**
 * Encapsulates isolate-level caching and backoff for `/download` resolution so production shares one
 * instance per Worker isolate while tests create fresh isolated instances.
 */
export class DownloadResolver {
  private r2TagMemo: { tag: string; until: number } | null = null;
  private r2FailedAt: number | null = null;
  private r2AssetMemo = new Map<string, { found: boolean; until: number }>();

  /** The last good GitHub answer. Kept past its TTL so a GitHub outage still sends visitors to a file. */
  private githubMemo: { release: Release; until: number } | null = null;
  private githubFailedAt: number | null = null;

  async resolve(os: Os | null, origin: string, deps: DownloadDeps): Promise<ResolveResult> {
    if (os === null) return { location: RELEASE, tag: null };

    if (os === 'mac' || os === 'linux') {
      const r2Tag = await this.latestR2Tag(origin, deps);
      if (r2Tag !== null) {
        const url = r2AssetUrl(r2Tag, os);
        if (await this.hasR2Asset(r2Tag, os, url, origin, deps)) {
          return { location: url, tag: r2Tag };
        }
      }
    }

    const release = await this.latestGithubRelease(origin, deps);
    const name = release && assetFor(release.names, os);
    if (release && name) {
      return {
        location: `${REPO}/releases/download/${encodeURIComponent(release.tag)}/${encodeURIComponent(name)}`,
        tag: release.tag,
      };
    }
    return { location: RELEASE, tag: null };
  }

  private rememberR2Asset(key: string, found: boolean, until: number, now: number): void {
    this.r2AssetMemo.delete(key);
    this.r2AssetMemo.set(key, { found, until });
    if (this.r2AssetMemo.size > MAX_R2_ASSET_MEMO) {
      for (const [entryKey, entry] of this.r2AssetMemo) {
        if (entry.until <= now) this.r2AssetMemo.delete(entryKey);
      }
      while (this.r2AssetMemo.size > MAX_R2_ASSET_MEMO) {
        const oldest = this.r2AssetMemo.keys().next().value;
        if (oldest === undefined) break;
        this.r2AssetMemo.delete(oldest);
      }
    }
  }

  private async latestR2Tag(origin: string, deps: DownloadDeps): Promise<string | null> {
    const now = deps.now();
    if (this.r2TagMemo && this.r2TagMemo.until > now) return this.r2TagMemo.tag;

    const key = new Request(`${origin}/__download/r2-latest`);
    const cache = await safeOpenCache(deps);
    try {
      const hit = await cache?.match(key);
      if (hit?.ok) {
        const remainingMs = remainingCacheMs(hit, R2_TTL_SECONDS);
        if (remainingMs > 0) {
          const tag = parseR2Tag(await hit.text());
          if (tag) {
            this.r2TagMemo = { tag, until: now + remainingMs };
            return tag;
          }
        } else {
          await hit.body?.cancel().catch(() => {});
        }
      }
    } catch {}

    if (this.r2FailedAt !== null && now - this.r2FailedAt < RETRY_MS) return null;

    try {
      const response = await deps.fetch(R2_LATEST_URL, {
        headers: { 'User-Agent': USER_AGENT },
        signal: timeoutSignal(deps),
      });
      if (!response.ok) {
        await response.body?.cancel().catch(() => {});
        this.r2FailedAt = now;
        this.r2TagMemo = null;
        return null;
      }
      const tag = parseR2Tag(await response.text());
      if (!tag) {
        this.r2FailedAt = now;
        this.r2TagMemo = null;
        return null;
      }
      this.r2TagMemo = { tag, until: now + R2_TTL_SECONDS * 1000 };
      this.r2FailedAt = null;
      await cache
        ?.put(
          key,
          new Response(tag, {
            headers: { 'Content-Type': 'text/plain', 'Cache-Control': `max-age=${R2_TTL_SECONDS}` },
          }),
        )
        .catch(() => {});
      return tag;
    } catch {
      this.r2FailedAt = now;
      this.r2TagMemo = null;
      return null;
    }
  }

  private async hasR2Asset(tag: string, os: R2Os, url: string, origin: string, deps: DownloadDeps): Promise<boolean> {
    const now = deps.now();
    const memoKey = `${tag}:${os}`;
    const cached = this.r2AssetMemo.get(memoKey);
    if (cached && cached.until > now) return cached.found;

    const cacheKey = new Request(`${origin}/__download/r2-asset/${encodeURIComponent(tag)}/${os}`);
    const cache = await safeOpenCache(deps);
    try {
      const hit = await cache?.match(cacheKey);
      if (hit?.ok) {
        const remainingMs = remainingCacheMs(hit, R2_ASSET_TTL_SECONDS);
        await hit.body?.cancel().catch(() => {});
        if (remainingMs > 0) {
          this.rememberR2Asset(memoKey, true, now + remainingMs, now);
          return true;
        }
      }
    } catch {}

    try {
      const response = await deps.fetch(url, {
        method: 'HEAD',
        redirect: 'manual',
        headers: { 'User-Agent': USER_AGENT },
        signal: timeoutSignal(deps),
      });
      await response.body?.cancel().catch(() => {});
      if (response.status >= 200 && response.status < 300) {
        this.rememberR2Asset(memoKey, true, now + R2_ASSET_TTL_SECONDS * 1000, now);
        await cache
          ?.put(
            cacheKey,
            new Response('ok', {
              headers: { 'Content-Type': 'text/plain', 'Cache-Control': `max-age=${R2_ASSET_TTL_SECONDS}` },
            }),
          )
          .catch(() => {});
        return true;
      }
      this.rememberR2Asset(memoKey, false, now + RETRY_MS, now);
      return false;
    } catch {
      this.rememberR2Asset(memoKey, false, now + RETRY_MS, now);
      return false;
    }
  }

  /**
   * When the API fails (most often its 60-an-hour limit on a shared Worker IP), the release page's own redirect still
   * names the tag, and it has no API limit. The asset names are then built the way packages/desktop/scripts/
   * release-version.ts builds them: `Portato-<version><suffix>`, the tag being `v<version>`.
   */
  private async releaseFromRedirect(deps: DownloadDeps): Promise<Release | null> {
    const response = await deps.fetch(RELEASE, {
      method: 'HEAD',
      redirect: 'manual',
      headers: { 'User-Agent': USER_AGENT },
      signal: timeoutSignal(deps),
    });
    await response.body?.cancel().catch(() => {});
    const location = response.headers.get('Location') ?? '';
    const marker = '/releases/tag/';
    const at = location.indexOf(marker);
    if (at < 0) return null;
    const tag = decodeURIComponent(location.slice(at + marker.length));
    const version = tag.startsWith('v') ? tag.slice(1) : tag;
    if (version === '' || version.includes('/')) return null;
    return { tag, names: Object.values(ASSET_SUFFIX).map((suffix) => `Portato-${version}${suffix}`) };
  }

  /**
   * Without GITHUB_TOKEN, GitHub allows 60 API calls an hour per IP, and Workers share their outgoing IPs, so the answer
   * is cached twice: in this isolate and in the data center's cache.
   */
  private async latestGithubRelease(origin: string, deps: DownloadDeps): Promise<Release | null> {
    const now = deps.now();
    if (this.githubMemo && this.githubMemo.until > now) return this.githubMemo.release;

    const key = new Request(`${origin}/__download/latest-release`);
    const cache = await safeOpenCache(deps);
    try {
      const hit = await cache?.match(key);
      const release = hit ? parseRelease(await hit.json()) : null;
      if (release) {
        this.githubMemo = { release, until: now + RETRY_MS };
        return release;
      }
    } catch {}

    if (this.githubFailedAt !== null && now - this.githubFailedAt < RETRY_MS) {
      return this.githubMemo?.release ?? null;
    }

    try {
      const response = await deps.fetch(GITHUB_API, {
        headers: {
          Accept: 'application/vnd.github+json',
          'User-Agent': USER_AGENT,
          'X-GitHub-Api-Version': '2022-11-28',
          ...(deps.githubToken ? { Authorization: `Bearer ${deps.githubToken}` } : {}),
        },
        signal: timeoutSignal(deps),
      });
      if (!response.ok) {
        await response.body?.cancel().catch(() => {});
        throw new Error(`GitHub answered ${response.status}`);
      }
      const release = parseRelease(await response.json());
      if (!release) throw new Error('GitHub answered invalid release');
      this.githubMemo = { release, until: now + GITHUB_TTL_SECONDS * 1000 };
      this.githubFailedAt = null;
      const body = JSON.stringify({
        tag_name: release.tag,
        assets: release.names.map((name) => ({ name, state: 'uploaded' })),
      });
      await cache
        ?.put(
          key,
          new Response(body, {
            headers: { 'Content-Type': 'application/json', 'Cache-Control': `max-age=${GITHUB_TTL_SECONDS}` },
          }),
        )
        .catch(() => {});
      return release;
    } catch {
      this.githubFailedAt = now;
      if (this.githubMemo) return this.githubMemo.release;
      try {
        const release = await this.releaseFromRedirect(deps);
        if (release) this.githubMemo = { release, until: now + RETRY_MS };
        return release;
      } catch {
        return null;
      }
    }
  }
}
