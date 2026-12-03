/** An app version `X.Y.Z`: three whole numbers, nothing before or after. */
export interface AppVersion {
  major: number;
  minor: number;
  patch: number;
}

function wholeNumber(part: string): number | null {
  if (part.length === 0 || part.length > 9) return null;
  if (part.length > 1 && part[0] === '0') return null;
  let value = 0;
  for (const ch of part) {
    const digit = ch.charCodeAt(0) - 48;
    if (digit < 0 || digit > 9) return null;
    value = value * 10 + digit;
  }
  return value;
}

/** `X.Y.Z`, or null for anything else (a pre-release tag, a `v` prefix, spaces, a missing part). */
export function parseAppVersion(text: string): AppVersion | null {
  const parts = text.split('.');
  if (parts.length !== 3) return null;
  const [major, minor, patch] = parts.map(wholeNumber);
  if (major === null || minor === null || patch === null) return null;
  if (major === undefined || minor === undefined || patch === undefined) return null;
  return { major, minor, patch };
}

/** Negative when `a` is older than `b`, 0 when equal, positive when newer; null when either is not `X.Y.Z`. */
export function compareAppVersions(a: string, b: string): number | null {
  const left = parseAppVersion(a);
  const right = parseAppVersion(b);
  if (left === null || right === null) return null;
  if (left.major !== right.major) return left.major - right.major;
  if (left.minor !== right.minor) return left.minor - right.minor;
  return left.patch - right.patch;
}
