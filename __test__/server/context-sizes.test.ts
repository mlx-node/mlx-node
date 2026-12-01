/** The server's per-session size files: the oldest past the cap and crashed temp files are removed. */

import { mkdtempSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { pruneContextSizes } from '../../packages/server/src/context-sizes.js';

const dirs: string[] = [];

afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function folder(): string {
  const dir = mkdtempSync(join(tmpdir(), 'context-sizes-'));
  dirs.push(dir);
  return dir;
}

function put(dir: string, name: string, secondsAgo: number): void {
  const path = join(dir, name);
  writeFileSync(path, '{}');
  const at = Date.now() / 1000 - secondsAgo;
  utimesSync(path, at, at);
}

describe('pruneContextSizes', () => {
  it('removes the oldest files past the cap and keeps the newest', () => {
    const dir = folder();
    for (let i = 0; i < 8; i++) put(dir, `session-${i}.json`, 100 - i);
    pruneContextSizes(dir, 5);
    expect(readdirSync(dir).sort()).toEqual([3, 4, 5, 6, 7].map((i) => `session-${i}.json`));
  });

  it('removes a temp file older than a minute and keeps a fresh one', () => {
    const dir = folder();
    put(dir, '.old.1.tmp', 120);
    put(dir, '.new.1.tmp', 1);
    put(dir, 'kept.json', 5);
    pruneContextSizes(dir, 5);
    expect(readdirSync(dir).sort()).toEqual(['.new.1.tmp', 'kept.json']);
  });

  it('does nothing for a missing folder', () => {
    expect(() => pruneContextSizes(join(tmpdir(), 'no-such-context-sizes-folder'))).not.toThrow();
  });
});
