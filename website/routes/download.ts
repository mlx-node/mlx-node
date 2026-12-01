import { downloads } from '@schema';
import { defineHandler } from 'void';
import { db } from 'void/db';
import { env } from 'void/env';

import { RELEASE, REPO } from '../src/data/links.ts';
import { ASSET_SUFFIX, assetFor, pickOs } from './_pick.ts';

const API = 'https://api.github.com/repos/mlx-node/mlx-node/releases/latest';
const TTL_SECONDS = 600;
/** After a failed GitHub call, wait this long before the next one, so a rate limit is not hit again on every click. */
const RETRY_MS = 60_000;
const CACHE_NAME = 'portato-download';

interface Release {
  tag: string;
  names: string[];
}

/** The last good answer. Kept past its TTL, so a GitHub outage still sends people to a file. */
let memo: { release: Release; until: number } | null = null;
let failedAt = 0;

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

/**
 * When the API fails (most often its 60-an-hour limit on a shared Worker IP), the release page's own redirect still
 * names the tag, and it has no API limit. The asset names are then built the way packages/desktop/scripts/
 * release-version.ts builds them: `Portato-<version><suffix>`, the tag being `v<version>`.
 */
async function releaseFromRedirect(): Promise<Release | null> {
  const response = await fetch(RELEASE, {
    method: 'HEAD',
    redirect: 'manual',
    headers: { 'User-Agent': 'portato-site-download' },
    signal: AbortSignal.timeout(5000),
  });
  const location = response.headers.get('Location') ?? '';
  const marker = '/releases/tag/';
  const at = location.indexOf(marker);
  if (at < 0) return null;
  const tag = decodeURIComponent(location.slice(at + marker.length));
  const version = tag.startsWith('v') ? tag.slice(1) : tag;
  if (version === '' || version.includes('/')) return null;
  return { tag, names: Object.values(ASSET_SUFFIX).map((suffix) => `Portato-${version}${suffix}`) };
}

async function openCache(): Promise<Cache | null> {
  try {
    return typeof caches === 'undefined' ? null : await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

/**
 * Without GITHUB_TOKEN, GitHub allows 60 API calls an hour per IP, and Workers share their outgoing IPs, so the answer
 * is cached twice: in this isolate and in the data center's cache.
 */
async function latestRelease(origin: string): Promise<Release | null> {
  const now = Date.now();
  if (memo && memo.until > now) return memo.release;
  const key = new Request(`${origin}/__download/latest-release`);
  const cache = await openCache();
  try {
    const hit = await cache?.match(key);
    const release = hit ? parseRelease(await hit.json()) : null;
    if (release) {
      memo = { release, until: now + RETRY_MS };
      return release;
    }
  } catch {}
  if (now - failedAt < RETRY_MS) return memo?.release ?? null;
  try {
    const response = await fetch(API, {
      headers: {
        Accept: 'application/vnd.github+json',
        'User-Agent': 'portato-site-download',
        'X-GitHub-Api-Version': '2022-11-28',
        ...(env.GITHUB_TOKEN ? { Authorization: `Bearer ${env.GITHUB_TOKEN}` } : {}),
      },
      signal: AbortSignal.timeout(5000),
    });
    const release = response.ok ? parseRelease(await response.json()) : null;
    if (!release) throw new Error(`GitHub answered ${response.status}`);
    memo = { release, until: now + TTL_SECONDS * 1000 };
    const body = JSON.stringify({
      tag_name: release.tag,
      assets: release.names.map((name) => ({ name, state: 'uploaded' })),
    });
    await cache
      ?.put(
        key,
        new Response(body, {
          headers: { 'Content-Type': 'application/json', 'Cache-Control': `max-age=${TTL_SECONDS}` },
        }),
      )
      .catch(() => {});
    return release;
  } catch {
    failedAt = now;
    if (memo) return memo.release;
    try {
      const release = await releaseFromRedirect();
      if (release) memo = { release, until: now + RETRY_MS };
      return release;
    } catch {
      return null;
    }
  }
}

/** 302 to the latest arm64 build for the visitor's OS, or to the latest release page when there is none to give. */
export const GET = defineHandler(async (c) => {
  const os = pickOs({
    os: c.req.query('os'),
    platformHint: c.req.header('Sec-CH-UA-Platform'),
    archHint: c.req.header('Sec-CH-UA-Arch'),
    bitnessHint: c.req.header('Sec-CH-UA-Bitness'),
    userAgent: c.req.header('User-Agent'),
  });
  let location = RELEASE;
  let tag: string | null = null;
  if (os) {
    const release = await latestRelease(new URL(c.req.url).origin);
    const name = release && assetFor(release.names, os);
    if (release && name) {
      tag = release.tag;
      location = `${REPO}/releases/download/${encodeURIComponent(release.tag)}/${encodeURIComponent(name)}`;
    }
  }
  // HEAD (link checkers, previews) is answered the same way but not counted.
  if (c.req.method === 'GET') {
    const write = db
      .insert(downloads)
      .values({ os, tag, target: tag ? 'file' : 'releases' })
      .then(
        () => {},
        () => {},
      );
    try {
      c.executionCtx.waitUntil(write);
    } catch {
      await write;
    }
  }
  return new Response(null, {
    status: 302,
    headers: {
      Location: location,
      'Cache-Control': 'no-store',
      Vary: 'Sec-CH-UA-Platform, Sec-CH-UA-Arch, Sec-CH-UA-Bitness, User-Agent',
    },
  });
});
