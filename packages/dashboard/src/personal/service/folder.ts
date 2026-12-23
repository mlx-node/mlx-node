/** The files of Personal's folder that go as a whole. */

import { existsSync, readdirSync, renameSync, rmSync } from 'node:fs';
import { join } from 'node:path';

import { PERSONAL_DB_FILE } from '../store/open.js';

const LOGS = ['-wal', '-shm'];

export function hasStoreFile(dir: string): boolean {
  return existsSync(join(dir, PERSONAL_DB_FILE));
}

/** The damaged store gets another name, `stamp` in it. Its logs go first: a new store would take them for its own. */
export function setStoreAside(dir: string, stamp: string): void {
  const from = join(dir, PERSONAL_DB_FILE);
  const to = freeName(dir, `personal-damaged-${stamp}`);
  for (const end of LOGS) if (existsSync(from + end)) renameSync(from + end, to + end);
  renameSync(from, to);
}

function freeName(dir: string, name: string): string {
  for (let n = 1; ; n++) {
    const path = join(dir, `${name}${n === 1 ? '' : `-${n}`}.sqlite`);
    if (!existsSync(path)) return path;
  }
}

/** Deletes everything but the store, which is open, and the socket the tools listen on. Throws what stayed. */
export function emptyFolder(dir: string): void {
  let failed: unknown = null;
  for (const name of readdirSync(dir)) {
    if (name.startsWith(PERSONAL_DB_FILE) || name.endsWith('.sock')) continue;
    try {
      rmSync(join(dir, name), { recursive: true, force: true });
    } catch (error) {
      failed ??= error;
    }
  }
  if (failed !== null) throw failed;
}
