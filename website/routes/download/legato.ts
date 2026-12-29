import { defineHandler } from 'void';

import { RELEASES, REPO } from '../../src/data/links.ts';

/** The file that always is the newest version (docs/legato-mac.md, "Release"). */
const FILE = `${REPO}/releases/download/legato-mac/Legato.dmg`;
const FOUND_MS = 600_000;
const MISSING_MS = 60_000;

let memo: { found: boolean; until: number } | null = null;

/** GitHub answers a release file with a redirect to its storage, and a file that does not exist with 404. */
async function isOut(): Promise<boolean> {
  if (memo !== null && memo.until > Date.now()) return memo.found;
  try {
    const { status } = await fetch(FILE, {
      method: 'HEAD',
      redirect: 'manual',
      headers: { 'User-Agent': 'portato-site-download' },
      signal: AbortSignal.timeout(5000),
    });
    // An error such as 429 or 503 says nothing about the file.
    if (status < 400 || status === 404) {
      const found = status !== 404;
      memo = { found, until: Date.now() + (found ? FOUND_MS : MISSING_MS) };
    }
  } catch {
    // Not reached, or too slow: the last answer stays.
  }
  return memo?.found ?? false;
}

/** 302 to Legato for Mac, or to the list of releases while there is no file. */
export const GET = defineHandler(async () => {
  const location = (await isOut()) ? FILE : RELEASES;
  return new Response(null, { status: 302, headers: { Location: location, 'Cache-Control': 'no-store' } });
});
