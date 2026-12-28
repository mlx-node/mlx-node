import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  CACHE_DISK_SETTING_ERROR,
  CacheDiskSettingError,
  inferenceSettingsPath,
  normalizeCacheDiskSetting,
  readCacheDiskSetting,
  readCacheDiskSettingSync,
  writeCacheDiskSetting,
} from '../../../packages/server/src/host/inference-settings.js';
import { resolveMlxNodeHome } from '../../../packages/server/src/host/paths.js';

const dirs: string[] = [];

function settingsFile(): string {
  const dir = mkdtempSync(join(tmpdir(), 'inference-settings-'));
  dirs.push(dir);
  return join(dir, 'desktop', 'inference-settings.json');
}

function writeRaw(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, text);
}

afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe('the shared desktop inference settings path', () => {
  it('is the desktop folder under ~/.mlx-node, beside the other app-shared files', () => {
    expect(inferenceSettingsPath()).toBe(join(resolveMlxNodeHome(), 'desktop', 'inference-settings.json'));
  });
});

describe('normalizeCacheDiskSetting', () => {
  it('keeps auto, 0 and a size in the native --max-cache-disk form', () => {
    expect(normalizeCacheDiskSetting('auto')).toBe('auto');
    expect(normalizeCacheDiskSetting(' AUTO ')).toBe('auto');
    expect(normalizeCacheDiskSetting('0')).toBe('0');
    expect(normalizeCacheDiskSetting(' 0 ')).toBe('0');
    expect(normalizeCacheDiskSetting('100G')).toBe('100G');
    expect(normalizeCacheDiskSetting(' 100g ')).toBe('100G');
    expect(normalizeCacheDiskSetting('2.5g')).toBe('2.5G');
    expect(normalizeCacheDiskSetting(String(64 * 1024 ** 3))).toBe(String(64 * 1024 ** 3));
  });

  it('rejects anything parseMaxCacheDisk refuses, with the app-facing message', () => {
    for (const invalid of ['', '   ', 'lots', '0G', '-1G', '100X', '100 G']) {
      expect(() => normalizeCacheDiskSetting(invalid), invalid).toThrow(CACHE_DISK_SETTING_ERROR);
      expect(() => normalizeCacheDiskSetting(invalid), invalid).toThrow(CacheDiskSettingError);
    }
  });
});

describe('the shared settings file', () => {
  it('writes versioned JSON atomically with private permissions and reads it back', async () => {
    const path = settingsFile();
    expect(await writeCacheDiskSetting(path, '100G')).toBe('100G');
    expect(readFileSync(path, 'utf8')).toBe('{"version":1,"cacheDisk":"100G","standby":false}\n');
    expect(readdirSync(dirname(path))).toEqual(['inference-settings.json']);
    if (process.platform !== 'win32') expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(readCacheDiskSettingSync(path)).toEqual({ cacheDisk: '100G', problem: null });
    expect(await readCacheDiskSetting(path)).toEqual({ cacheDisk: '100G', problem: null });
  });

  it('reads a missing file as auto with no problem, and does not create one', async () => {
    const path = settingsFile();
    expect(readCacheDiskSettingSync(path)).toEqual({ cacheDisk: 'auto', problem: null });
    expect(await readCacheDiskSetting(path)).toEqual({ cacheDisk: 'auto', problem: null });
    expect(existsSync(dirname(path))).toBe(false);
  });

  it('falls back to auto and reports every unusable file instead of throwing', async () => {
    const cases: Array<{ text: string; reason: string }> = [
      { text: '{ not json', reason: 'is not valid JSON' },
      { text: '[]', reason: 'must hold a JSON object' },
      { text: 'null', reason: 'must hold a JSON object' },
      { text: '{"version":2,"cacheDisk":"100G"}', reason: 'unsupported version' },
      { text: '{"version":1}', reason: 'has no cacheDisk string' },
      { text: '{"version":1,"cacheDisk":"lots"}', reason: CACHE_DISK_SETTING_ERROR },
    ];
    for (const { text, reason } of cases) {
      const path = settingsFile();
      writeRaw(path, text);
      const sync = readCacheDiskSettingSync(path);
      expect(sync.cacheDisk, text).toBe('auto');
      expect(sync.problem, text).toContain(path);
      expect(sync.problem, text).toContain(reason);
      const asyncRead = await readCacheDiskSetting(path);
      expect(asyncRead, text).toEqual(sync);
    }
  });

  it('reports a path it cannot read at all', () => {
    const path = settingsFile();
    mkdirSync(path, { recursive: true });
    const result = readCacheDiskSettingSync(path);
    expect(result.cacheDisk).toBe('auto');
    expect(result.problem).toContain('Could not read');
    expect(result.problem).toContain(path);
  });

  it('rejects an invalid write before touching the file, leaving a saved value intact', async () => {
    const path = settingsFile();
    await expect(writeCacheDiskSetting(path, 'lots')).rejects.toThrow(CACHE_DISK_SETTING_ERROR);
    expect(existsSync(dirname(path))).toBe(false);

    expect(await writeCacheDiskSetting(path, '0')).toBe('0');
    await expect(writeCacheDiskSetting(path, 'lots')).rejects.toThrow(CacheDiskSettingError);
    expect(readFileSync(path, 'utf8')).toBe('{"version":1,"cacheDisk":"0","standby":false}\n');
    expect(readdirSync(dirname(path))).toEqual(['inference-settings.json']);
  });
});
