import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { renameSyncWithWinRetry, writeFileAtomic } from '../src/agent-sessions/writes.js';

describe('agent-sessions writes Windows rename retry', () => {
  let dir: string;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-agent-writes-'));
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });

  it('writeFileAtomic atomically writes and replaces without leaving temp files', () => {
    const file = join(dir, 'summary.json');
    writeFileAtomic(file, '{"v":1}');
    expect(readFileSync(file, 'utf8')).toBe('{"v":1}');
    writeFileAtomic(file, '{"v":2}');
    expect(readFileSync(file, 'utf8')).toBe('{"v":2}');
    expect(readdirSync(dir)).toEqual(['summary.json']);
  });

  it('retries transient EPERM/EACCES/EBUSY on win32 with bounded backoff', () => {
    for (const code of ['EPERM', 'EACCES', 'EBUSY'] as const) {
      let calls = 0;
      const waits: number[] = [];
      renameSyncWithWinRetry(
        'a.tmp',
        'a.json',
        () => {
          calls += 1;
          if (calls < 3) throw Object.assign(new Error(code), { code });
        },
        'win32',
        (ms) => {
          waits.push(ms);
        },
      );
      expect(calls).toBe(3);
      expect(waits).toEqual([2, 4]);
    }
  });

  it('rethrows after exhausting retries and skips retry on non-transient errors or off win32', () => {
    let exhausted = 0;
    const waits: number[] = [];
    expect(() =>
      renameSyncWithWinRetry(
        'a.tmp',
        'a.json',
        () => {
          exhausted += 1;
          throw Object.assign(new Error('busy'), { code: 'EBUSY' });
        },
        'win32',
        (ms) => {
          waits.push(ms);
        },
      ),
    ).toThrow('busy');
    expect(exhausted).toBe(6);
    expect(waits).toEqual([2, 4, 8, 12, 20]);

    let enoentCalls = 0;
    expect(() =>
      renameSyncWithWinRetry(
        'a.tmp',
        'a.json',
        () => {
          enoentCalls += 1;
          throw Object.assign(new Error('missing'), { code: 'ENOENT' });
        },
        'win32',
        () => {},
      ),
    ).toThrow('missing');
    expect(enoentCalls).toBe(1);

    let darwinCalls = 0;
    expect(() =>
      renameSyncWithWinRetry(
        'a.tmp',
        'a.json',
        () => {
          darwinCalls += 1;
          throw Object.assign(new Error('perm'), { code: 'EPERM' });
        },
        'darwin',
        () => {},
      ),
    ).toThrow('perm');
    expect(darwinCalls).toBe(1);
  });
});
