/**
 * The Gmail access token file: the one-hour access token and nothing else, mode 0600 in a 0700 folder. The host
 * writes it with a temp file and a rename, so a reader sees the old token or the new one, never a part; `mlx_gmail`
 * reads it at every call. The refresh token is never written here: it stays in the Keychain.
 */

import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { chmod, mkdir, rename, unlink, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

/** A token longer than this is not one Google gave. */
export const TOKEN_MAX_CHARS = 4096;

/** Printable ASCII without spaces, 1 to {@link TOKEN_MAX_CHARS} characters. */
export function isTokenText(value: string): boolean {
  if (value.length === 0 || value.length > TOKEN_MAX_CHARS) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return false;
  }
  return true;
}

/** The token the file holds, or null for no file, an empty one or anything that is not a token. */
export function readTokenFile(path: string): string | null {
  if (path === '') return null;
  let raw: string;
  try {
    raw = readFileSync(path, 'utf8');
  } catch {
    return null;
  }
  const token = raw.trim();
  return isTokenText(token) ? token : null;
}

export async function writeTokenFile(path: string, token: string): Promise<void> {
  if (!isTokenText(token)) throw new Error('not a token');
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  await chmod(dirname(path), 0o700);
  const temp = `${path}.${randomUUID()}.tmp`;
  try {
    await writeFile(temp, token, { mode: 0o600, flag: 'wx' });
    await rename(temp, path);
  } finally {
    await unlink(temp).catch(() => {});
  }
}

export async function removeTokenFile(path: string): Promise<void> {
  try {
    await unlink(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
}
