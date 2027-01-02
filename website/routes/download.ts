import { downloads } from '@schema';
import { defineHandler } from 'void';
import { db } from 'void/db';
import { env } from 'void/env';

import { CACHE_NAME, DownloadResolver } from '../src/download/resolve';
import { pickOs } from './_pick';

/** One for the isolate: every request shares the R2 and GitHub download caches. */
const resolver = new DownloadResolver();

async function openCache(): Promise<Cache | null> {
  try {
    return typeof caches === 'undefined' ? null : await caches.open(CACHE_NAME);
  } catch {
    return null;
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
  const { location, tag } = await resolver.resolve(os, new URL(c.req.url).origin, {
    // A Worker's fetch refuses to run as a method of another object.
    fetch: (input, init) => fetch(input, init),
    openCache,
    now: () => Date.now(),
    githubToken: env.GITHUB_TOKEN,
  });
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
