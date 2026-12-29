/**
 * The bundle rules over the real app: the built `dist` of every entry package and the installed `node_modules`.
 *
 * stage-app.test.ts proves the rules over fixtures, so it cannot see what a bundler or dependency update does to the
 * packages the app really bundles. Only the release workflow stages the whole app, because that needs the genui addon
 * of the target. The bundle needs neither an addon nor a certain CPU, so this runs wherever TypeScript is built.
 */

import { existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { brokenAppImports } from '../scripts/app-imports.js';
import { APP_ENTRIES } from '../scripts/app-layout.js';
import { bundleApp } from '../scripts/stage-app.js';

const REPO_ROOT = realpathSync(resolve(import.meta.dirname, '..', '..', '..'));

const built = Object.values(APP_ENTRIES).every((entry) =>
  existsSync(join(REPO_ROOT, 'packages', entry.package.slice('@mlx-node/'.length), entry.file)),
);

describe('bundleApp', () => {
  let appDir: string | undefined;
  afterEach(() => {
    if (appDir !== undefined) rmSync(appDir, { recursive: true, force: true });
  });

  // CI builds TypeScript first, so there a missing entry is a failure and never a skip.
  it.skipIf(!built && !process.env.CI)(
    'bundles the real app without breaking a rule',
    { timeout: 60_000 },
    async () => {
      appDir = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-app-bundle-')));
      writeFileSync(join(appDir, 'package.json'), JSON.stringify({ private: true, type: 'module' }));

      expect(await bundleApp(REPO_ROOT, appDir)).toBeGreaterThan(Object.keys(APP_ENTRIES).length);
      expect(brokenAppImports(appDir)).toEqual([]);
    },
  );
});
