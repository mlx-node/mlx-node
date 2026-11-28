import { homedir } from 'node:os';
import { join, resolve } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  CACHE_DIR_ERROR,
  MAX_CACHE_DISK_ERROR,
  parseCacheDir,
  parseMaxCacheDisk,
  resolveCacheDisk,
} from '../../../packages/server/src/host/cache-disk.js';

describe('parseCacheDir', () => {
  it('expands bare ~ and ~/ on every platform', () => {
    expect(parseCacheDir('~')).toBe(homedir());
    expect(parseCacheDir('~/')).toBe(homedir());
    expect(parseCacheDir('~/prefix-cache')).toBe(join(homedir(), 'prefix-cache'));
    expect(parseCacheDir('~/nested/prefix-cache')).toBe(join(homedir(), 'nested', 'prefix-cache'));
  });

  it('expands ~\\ on win32 and leaves ~\\ unexpanded on POSIX', () => {
    expect(parseCacheDir('~\\', 'win32')).toBe(homedir());
    expect(parseCacheDir('~\\prefix-cache', 'win32')).toBe(join(homedir(), 'prefix-cache'));
    if (process.platform === 'win32') {
      expect(parseCacheDir('~\\nested\\prefix-cache')).toBe(join(homedir(), 'nested', 'prefix-cache'));
    }
    expect(parseCacheDir('~\\prefix-cache', 'darwin')).toBe(resolve('~\\prefix-cache'));
    expect(parseCacheDir('~other/cache', 'win32')).toBe(resolve('~other/cache'));
  });

  it('resolves relative paths and rejects blank values', () => {
    expect(parseCacheDir('rel/cache')).toBe(resolve('rel/cache'));
    expect(() => parseCacheDir('')).toThrow(CACHE_DIR_ERROR);
    expect(() => parseCacheDir('   ')).toThrow(CACHE_DIR_ERROR);
  });
});

describe('parseMaxCacheDisk & resolveCacheDisk', () => {
  it('parses auto, 0, and byte sizes', () => {
    expect(parseMaxCacheDisk('auto')).toBe('auto');
    expect(parseMaxCacheDisk(' 0 ')).toBe('0');
    expect(parseMaxCacheDisk('16G')).toBe(String(16 * 1024 ** 3));
    expect(() => parseMaxCacheDisk('nope')).toThrow(MAX_CACHE_DISK_ERROR);
  });

  it('enforces --cache-dir dependencies on persistent SSD cache', () => {
    expect(resolveCacheDisk({ cacheDisk: 'auto', persistPagedCache: true, cacheDir: '/c' })).toEqual({
      cacheDisk: 'auto',
      cacheDir: '/c',
    });
    expect(() => resolveCacheDisk({ cacheDisk: '0', persistPagedCache: true, cacheDir: '/c' })).toThrow(
      '--cache-dir needs the SSD cache --max-cache-disk 0 turns off',
    );
    expect(() =>
      resolveCacheDisk({ cacheDisk: 'auto', persistPagedCache: false, offByFlag: true, cacheDir: '/c' }),
    ).toThrow('--cache-dir needs the persistent cache --no-persist-cache turns off');
  });
});
