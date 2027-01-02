/** Which Portato build a request should get. Pure: headers in, an OS (or null for the releases page) out. */

export type Os = 'mac' | 'windows' | 'linux';

export interface PickInput {
  /** The `?os=` query value. */
  os?: string | null;
  platformHint?: string | null;
  archHint?: string | null;
  bitnessHint?: string | null;
  userAgent?: string | null;
}

/** Every build is arm64. Matched as the end of an asset name, so the version in the name never matters. */
export const ASSET_SUFFIX: Record<Os, string> = {
  mac: '-arm64.dmg',
  windows: '-win32-arm64-setup.exe',
  linux: '-linux-arm64.deb',
};

const OVERRIDES: readonly Os[] = ['mac', 'windows', 'linux'];

/** Client hints are structured-header strings: `"macOS"`, `"arm"`, `""`. */
function unquote(value: string | null | undefined): string {
  const text = (value ?? '').trim();
  return text.length >= 2 && text.startsWith('"') && text.endsWith('"') ? text.slice(1, -1) : text;
}

function osFromHint(platform: string): Os | null {
  if (platform === 'macOS') return 'mac';
  if (platform === 'Windows') return 'windows';
  if (platform === 'Linux') return 'linux';
  return null;
}

function osFromUserAgent(ua: string): Os | null {
  const lower = ua.toLowerCase();
  for (const word of ['bot', 'crawl', 'spider', 'slurp']) if (lower.includes(word)) return null;
  // iPadOS Safari sends a Mac user agent by default, so an iPad is only caught here when it says so.
  if (ua.includes('iPhone') || ua.includes('iPad') || ua.includes('iPod')) return null;
  if (ua.includes('Android') || ua.includes('CrOS')) return null;
  if (ua.includes('Windows')) return 'windows';
  if (ua.includes('Macintosh') || ua.includes('Mac OS X')) return 'mac';
  if (ua.includes('Linux')) return 'linux';
  return null;
}

/**
 * Hints win over the user agent. Without a hint only Linux user agents name the CPU: every browser on a Mac says
 * "Intel Mac OS X", and Windows browsers say "x64" under arm64 emulation too.
 */
function archOf(input: PickInput, os: Os): 'arm64' | 'other' | 'unknown' {
  const arch = unquote(input.archHint).toLowerCase();
  if (arch === 'arm') {
    const bits = unquote(input.bitnessHint);
    return bits === '' || bits === '64' ? 'arm64' : 'other';
  }
  if (arch !== '') return 'other';
  if (os !== 'linux') return 'unknown';
  const ua = input.userAgent ?? '';
  if (ua.includes('aarch64') || ua.includes('arm64')) return 'arm64';
  for (const token of ['x86_64', 'i686', 'i386', 'armv7', 'armv6']) if (ua.includes(token)) return 'other';
  return 'unknown';
}

/** The OS whose arm64 build to send, or null for the releases page. `?os=` skips detection and the arch check. */
export function pickOs(input: PickInput): Os | null {
  const forced = OVERRIDES.find((os) => os === input.os);
  if (forced) return forced;
  const platform = unquote(input.platformHint);
  const os = platform !== '' ? osFromHint(platform) : osFromUserAgent(input.userAgent ?? '');
  if (os === null) return null;
  return archOf(input, os) === 'other' ? null : os;
}

/** The first uploaded asset named `Portato-…<suffix>`. */
export function assetFor(names: readonly string[], os: Os): string | null {
  const suffix = ASSET_SUFFIX[os];
  return names.find((name) => name.startsWith('Portato-') && name.endsWith(suffix)) ?? null;
}

export type WinArch = 'x64' | 'arm64';

export interface PickWinArchInput {
  /** The `?arch=` query value. */
  arch?: string | null;
  archHint?: string | null;
  bitnessHint?: string | null;
  userAgent?: string | null;
}

/** Pick x64 or arm64 for Windows downloads. Explicit `?arch=` wins; defaults to x64 when unspecified. */
export function pickWinArch(input: PickWinArchInput): WinArch {
  const forced = (input.arch ?? '').trim().toLowerCase();
  if (forced === 'arm64' || forced === 'x64') return forced;
  const arch = unquote(input.archHint).toLowerCase();
  if (arch === 'arm') {
    const bits = unquote(input.bitnessHint);
    if (bits === '' || bits === '64') return 'arm64';
  }
  if (arch === 'x86') return 'x64';
  const ua = (input.userAgent ?? '').toLowerCase();
  if (ua.includes('arm64') || ua.includes('aarch64')) return 'arm64';
  return 'x64';
}
