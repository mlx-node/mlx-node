import { defineHandler } from 'void';

import { RELEASES, REPO } from '../../src/data/links.ts';
import { pickWinArch, type WinArch } from '../_pick.ts';

/** Rolling Windows channel assets (docs/legato-mac.md, "Release"). */
const FILES: Record<WinArch, string> = {
  x64: `${REPO}/releases/download/legato-win/Legato-win-x64-setup.exe`,
  arm64: `${REPO}/releases/download/legato-win/Legato-win-arm64-setup.exe`,
};
const FOUND_MS = 600_000;
const MISSING_MS = 60_000;

const memo: Partial<Record<WinArch, { found: boolean; until: number }>> = {};

/** GitHub answers a release file with a redirect to its storage, and a file that does not exist with 404. */
async function isOut(arch: WinArch): Promise<boolean> {
  const cached = memo[arch];
  if (cached !== undefined && cached.until > Date.now()) return cached.found;
  try {
    const { status } = await fetch(FILES[arch], {
      method: 'HEAD',
      redirect: 'manual',
      headers: { 'User-Agent': 'portato-site-download' },
      signal: AbortSignal.timeout(5000),
    });
    // An error such as 429 or 503 says nothing about the file.
    if (status < 400 || status === 404) {
      const found = status !== 404;
      memo[arch] = { found, until: Date.now() + (found ? FOUND_MS : MISSING_MS) };
    }
  } catch {
    // Not reached, or too slow: the last answer stays.
  }
  return memo[arch]?.found ?? false;
}

/** 302 to Legato for Windows (x64 or ARM64), or to the list of releases while there is no file. */
export const GET = defineHandler(async (c) => {
  const arch = pickWinArch({
    arch: c.req.query('arch'),
    archHint: c.req.header('Sec-CH-UA-Arch'),
    bitnessHint: c.req.header('Sec-CH-UA-Bitness'),
    userAgent: c.req.header('User-Agent'),
  });
  const location = (await isOut(arch)) ? FILES[arch] : RELEASES;
  return new Response(null, {
    status: 302,
    headers: {
      Location: location,
      'Cache-Control': 'no-store',
      Vary: 'Sec-CH-UA-Arch, Sec-CH-UA-Bitness, User-Agent',
    },
  });
});
