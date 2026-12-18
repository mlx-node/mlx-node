function isAsciiLetter(code: number): boolean {
  return (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

/** `X:\…`, `X:/…` or `\\server\…`: a Windows path, where `\` parts names too and case does not count. */
export function isWindowsPath(path: string): boolean {
  const first = path.charCodeAt(0);
  if (first === 0x5c) return path.charCodeAt(1) === 0x5c;
  const third = path.charCodeAt(2);
  return isAsciiLetter(first) && path.charCodeAt(1) === 0x3a && (third === 0x5c || third === 0x2f);
}

function isSeparator(code: number, windows: boolean): boolean {
  return code === 0x2f || (windows && code === 0x5c);
}

/** Index of the last separator of `text` at or before `from`; -1 when none. */
export function lastSeparator(text: string, from: number, windows: boolean): number {
  for (let i = Math.min(from, text.length - 1); i >= 0; i -= 1) if (isSeparator(text.charCodeAt(i), windows)) return i;
  return -1;
}

/** The named parts of `path`, in order: no empty ones. */
export function pathParts(path: string): string[] {
  const windows = isWindowsPath(path);
  const parts: string[] = [];
  let end = path.length;
  while (end > 0) {
    const at = lastSeparator(path, end - 1, windows);
    if (at + 1 < end) parts.unshift(path.slice(at + 1, end));
    end = at;
  }
  return parts;
}

function folded(code: number): number {
  if (code === 0x5c) return 0x2f;
  return code >= 0x41 && code <= 0x5a ? code + 0x20 : code;
}

/** `text` starts with `head`; on Windows letters match in either case and `\` matches `/`. */
function startsWith(text: string, head: string, windows: boolean): boolean {
  if (!windows) return text.startsWith(head);
  if (text.length < head.length) return false;
  for (let i = 0; i < head.length; i += 1) if (folded(text.charCodeAt(i)) !== folded(head.charCodeAt(i))) return false;
  return true;
}

/**
 * `path` with the home folder written as `~`, the way a shell prompt shows it.
 * Only a whole leading folder matches: `/Users/ann2/x` is not under `/Users/ann`.
 */
export function tildePath(path: string, home: string | null): string {
  if (home === null) return path;
  const windows = isWindowsPath(home);
  if (!windows && !home.startsWith('/')) return path;
  let end = home.length;
  while (end > 1 && isSeparator(home.charCodeAt(end - 1), windows)) end -= 1;
  const root = home.slice(0, end);
  if (root === '/' || (windows && end <= 2)) return path;
  if (!startsWith(path, root, windows)) return path;
  if (path.length === root.length) return '~';
  if (isSeparator(path.charCodeAt(root.length), windows)) return `~${path.slice(root.length)}`;
  return path;
}

/** The scratch root's `~` form while the host state is not known; the host makes it `join(home, 'Portato')`. */
const SCRATCH_SHOWN = '~/Portato';

/** Where Work without a folder makes its folders, as people read it (`{root}` of the strings). */
export function scratchShown(root: string | null | undefined, home: string | null): string {
  return root === null || root === undefined ? SCRATCH_SHOWN : tildePath(root, home);
}
