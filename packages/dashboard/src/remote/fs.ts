/**
 * Safe async directory browser for `GET /api/remote/fs`, allowing a Remote Control client to pick a Work folder
 * on the paired host Mac without executing shell commands or exposing file contents.
 */

import { access, readdir, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';

import { ApiError } from '../api/errors.js';
import type { RemoteFsEntry, RemoteFsListResponse } from './types.js';

const MAX_ENTRIES = 500;
const MAX_PATH_CHARS = 4096;
const GIT_CHECK_BATCH = 32;

function resolveTargetPath(requestedPath: string | undefined, home: string): string {
  if (requestedPath === undefined || requestedPath.trim() === '') return home;
  if (requestedPath.length > MAX_PATH_CHARS || requestedPath.includes('\0')) {
    throw ApiError.badRequest('Invalid directory path.');
  }
  if (requestedPath === '~') return home;
  if (requestedPath.startsWith('~/') || requestedPath.startsWith('~\\')) {
    return resolve(home, requestedPath.slice(2));
  }
  return resolve(requestedPath);
}

function mapFsError(err: unknown, fallback: string): ApiError {
  const code = (err as NodeJS.ErrnoException).code;
  if (code === 'ENOENT') return ApiError.notFound('Directory not found.');
  if (code === 'ENOTDIR') return ApiError.badRequest('Path is not a directory.');
  if (code === 'EACCES' || code === 'EPERM') return ApiError.forbidden('Permission denied.');
  return ApiError.badRequest(fallback);
}

function compareNames(a: string, b: string): number {
  const cmp = a.localeCompare(b, 'en', { sensitivity: 'base' });
  if (cmp !== 0) return cmp;
  return a < b ? -1 : a > b ? 1 : 0;
}

async function isGitDirectory(dirPath: string): Promise<boolean> {
  try {
    await access(join(dirPath, '.git'));
    return true;
  } catch {
    return false;
  }
}

export async function listRemoteDirectory(requestedPath?: string, showHidden = false): Promise<RemoteFsListResponse> {
  const home = resolve(homedir());
  const dir = resolveTargetPath(requestedPath, home);

  let targetStat;
  try {
    targetStat = await stat(dir);
  } catch (err) {
    throw mapFsError(err, 'Unable to access directory.');
  }
  if (!targetStat.isDirectory()) {
    throw ApiError.badRequest('Path is not a directory.');
  }

  let dirents;
  try {
    dirents = await readdir(dir, { withFileTypes: true });
  } catch (err) {
    throw mapFsError(err, 'Unable to read directory.');
  }

  const candidates = dirents
    .filter((entry) => {
      if (!entry.isDirectory() && !entry.isSymbolicLink()) return false;
      if (!showHidden && entry.name.startsWith('.') && entry.name !== '.mlx-node') return false;
      return true;
    })
    .sort((a, b) => compareNames(a.name, b.name));

  const dirs: Array<{ name: string; path: string }> = [];
  for (const entry of candidates) {
    if (dirs.length >= MAX_ENTRIES) break;
    const entryPath = join(dir, entry.name);
    if (entry.isDirectory()) {
      dirs.push({ name: entry.name, path: entryPath });
      continue;
    }
    try {
      const linkStat = await stat(entryPath);
      if (linkStat.isDirectory()) {
        dirs.push({ name: entry.name, path: entryPath });
      }
    } catch {
      // Skip broken or unreadable symlinks safely.
    }
  }

  const entries: RemoteFsEntry[] = [];
  for (let i = 0; i < dirs.length; i += GIT_CHECK_BATCH) {
    const batch = dirs.slice(i, i + GIT_CHECK_BATCH);
    const gitFlags = await Promise.all(batch.map((item) => isGitDirectory(item.path)));
    for (let j = 0; j < batch.length; j++) {
      const item = batch[j]!;
      entries.push({
        name: item.name,
        path: item.path,
        isDirectory: true,
        isGitRepo: gitFlags[j]!,
      });
    }
  }

  const parentDir = dirname(dir);
  const parent = parentDir !== dir ? parentDir : null;

  return {
    path: dir,
    parent,
    home,
    entries,
  };
}
