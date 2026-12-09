/**
 * Portato's Cloudflare OAuth client in a packaged app: read from the build's env, written to the bundle, read back
 * from it. Nothing set: nothing bundled.
 */

import { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  bundleCloudflareClient,
  bundledCloudflareClientLine,
  CLOUDFLARE_CLIENT_FILE,
  cloudflareClientFileText,
  cloudflareClientFromEnv,
  parseCloudflareClientFile,
} from '../src/cloudflare-client.js';

describe('the bundled Cloudflare client', () => {
  it('needs a plain build variable', () => {
    expect(cloudflareClientFromEnv({})).toBeNull();
    expect(cloudflareClientFromEnv({ PORTATO_CLOUDFLARE_CLIENT_ID: '' })).toBeNull();
    expect(cloudflareClientFromEnv({ PORTATO_CLOUDFLARE_CLIENT_ID: 'cli ent' })).toBeNull();
    expect(cloudflareClientFromEnv({ PORTATO_CLOUDFLARE_CLIENT_ID: 'x'.repeat(513) })).toBeNull();
    expect(cloudflareClientFromEnv({ PORTATO_CLOUDFLARE_CLIENT_ID: ' client-id ' })).toBe('client-id');
  });

  it('round-trips through the file', () => {
    expect(parseCloudflareClientFile(cloudflareClientFileText('client-id'))).toBe('client-id');
    expect(parseCloudflareClientFile('{}')).toBeNull();
    expect(parseCloudflareClientFile('{"clientId":"id","x":1}')).toBeNull();
    expect(parseCloudflareClientFile('{"clientId":1}')).toBeNull();
    expect(parseCloudflareClientFile('["id"]')).toBeNull();
    expect(parseCloudflareClientFile('not json')).toBeNull();
  });

  it('logs only whether it was bundled', () => {
    expect(bundledCloudflareClientLine(true)).toBe('Cloudflare client: bundled');
    expect(bundledCloudflareClientLine(false)).toBe(
      'Cloudflare client: not set (Cloudflare setup uses an API token in this build)',
    );
  });
});

describe('the packagers', () => {
  it('write the file from the build env, and remove an old one when the env has none', () => {
    const resources = mkdtempSync(join(tmpdir(), 'mlx-cloudflare-client-'));
    const file = join(resources, CLOUDFLARE_CLIENT_FILE);
    expect(bundleCloudflareClient(resources, { PORTATO_CLOUDFLARE_CLIENT_ID: 'client-id' })).toBe(true);
    expect(parseCloudflareClientFile(readFileSync(file, 'utf8'))).toBe('client-id');
    expect(bundleCloudflareClient(resources, {})).toBe(false);
    expect(existsSync(file)).toBe(false);
    writeFileSync(file, 'stale');
    expect(bundleCloudflareClient(resources, { PORTATO_CLOUDFLARE_CLIENT_ID: 'cli ent' })).toBe(false);
    expect(existsSync(file)).toBe(false);
  });

  // Each packager writes `cloudflare-oauth.json` into the packaged app's resources folder, from the build's own env.
  it.each(['package.ts', 'package-windows.ts', 'package-linux.ts'])('%s bundles the client', (script) => {
    const source = readFileSync(join(import.meta.dirname, '..', 'scripts', script), 'utf8');
    expect(source.split('bundleCloudflareClient(resources, process.env)').length - 1).toBe(1);
    if (script === 'package-windows.ts') {
      // The `--app-only` phase (packageApp) writes it, so the signed directory and setup.exe / MSIX carry it.
      const packageApp = source.slice(
        source.indexOf('async function packageApp('),
        source.indexOf('async function main('),
      );
      expect(packageApp).toContain('bundleCloudflareClient(resources, process.env)');
    }
  });
});
