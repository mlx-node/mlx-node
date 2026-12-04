/**
 * Gmail's Google client in a packaged app: read from the build's env, written to the bundle, read back by MAIN, and
 * handed to the Control Panel as the two variables. Nothing set: nothing bundled.
 */

import { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  bundleGoogleClient,
  GOOGLE_CLIENT_FILE,
  googleClientEnv,
  googleClientFileText,
  googleClientFromEnv,
  parseGoogleClientFile,
} from '../src/google-client.js';
import { buildControlPanelEnv } from '../src/main/child-env.js';

describe('the bundled Google client', () => {
  it('needs both build variables', () => {
    expect(googleClientFromEnv({})).toBeNull();
    expect(googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: 'id' })).toBeNull();
    expect(googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: 'id', PORTATO_GOOGLE_CLIENT_SECRET: '' })).toBeNull();
    expect(googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: 'id', PORTATO_GOOGLE_CLIENT_SECRET: 'se cret' })).toBeNull();
  });

  it('round-trips through the file and reaches the panel env', () => {
    const values = googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: ' id ', PORTATO_GOOGLE_CLIENT_SECRET: 'secret' })!;
    expect(values).toEqual({ clientId: 'id', clientSecret: 'secret' });
    expect(parseGoogleClientFile(googleClientFileText(values))).toEqual(values);
    expect(parseGoogleClientFile('{"clientId":"id"}')).toBeNull();
    expect(parseGoogleClientFile('{"clientId":"id","clientSecret":"s","x":1}')).toBeNull();
    expect(parseGoogleClientFile('not json')).toBeNull();
    const env = buildControlPanelEnv({
      baseEnv: { PATH: '/bin', PORTATO_GOOGLE_CLIENT_ID: 'old' },
      modelsDir: null,
      googleClient: googleClientEnv(values),
    });
    expect(env.PORTATO_GOOGLE_CLIENT_ID).toBe('id');
    expect(env.PORTATO_GOOGLE_CLIENT_SECRET).toBe('secret');
    expect(
      buildControlPanelEnv({ baseEnv: { PATH: '/bin' }, modelsDir: null }).PORTATO_GOOGLE_CLIENT_ID,
    ).toBeUndefined();
  });
});

describe('the packagers', () => {
  const env = { PORTATO_GOOGLE_CLIENT_ID: 'id.apps.googleusercontent.com', PORTATO_GOOGLE_CLIENT_SECRET: 'GOCSPX-s' };

  it('write the file from the build env, and remove an old one when the env has none', () => {
    const resources = mkdtempSync(join(tmpdir(), 'mlx-google-client-'));
    const file = join(resources, GOOGLE_CLIENT_FILE);
    expect(bundleGoogleClient(resources, env)).toBe(true);
    expect(parseGoogleClientFile(readFileSync(file, 'utf8'))).toEqual({
      clientId: 'id.apps.googleusercontent.com',
      clientSecret: 'GOCSPX-s',
    });
    expect(bundleGoogleClient(resources, {})).toBe(false);
    expect(existsSync(file)).toBe(false);
    writeFileSync(file, 'stale');
    expect(bundleGoogleClient(resources, { PORTATO_GOOGLE_CLIENT_ID: 'id' })).toBe(false);
    expect(existsSync(file)).toBe(false);
  });

  // MAIN reads `process.resourcesPath/google-oauth.json` on every platform: each packager writes it into the packaged
  // app's resources folder, from the build's own env.
  it.each(['package.ts', 'package-windows.ts', 'package-linux.ts'])('%s bundles the client', (script) => {
    const source = readFileSync(join(import.meta.dirname, '..', 'scripts', script), 'utf8');
    expect(source.split('bundleGoogleClient(resources, process.env)').length - 1).toBe(1);
    if (script === 'package-windows.ts') {
      // The `--app-only` phase (packageApp) writes it, so the signed directory and setup.exe / MSIX carry it.
      const packageApp = source.slice(
        source.indexOf('async function packageApp('),
        source.indexOf('async function main('),
      );
      expect(packageApp).toContain('bundleGoogleClient(resources, process.env)');
    }
  });
});
