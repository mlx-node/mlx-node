import { mkdirSync, mkdtempSync, rmSync, truncateSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { LINUX_CUDA_HEADER_MARKERS } from '../../core/linux-cuda-include.js';
import { PDFJS_WORKER, pdfjsBase } from '../../dashboard/ui/pdfjs-assets.js';
import {
  assertLinuxAppRuntimeAssets,
  LINUX_ADDON,
  LINUX_APP_RUNTIME_DIRS,
  LINUX_APP_RUNTIME_FILES,
  readPackagedLinuxApp,
  resolveLinuxPayload,
} from '../scripts/linux-payload.js';
import { PayloadError } from '../scripts/payload.js';

let root: string;

function write(rel: string, content = rel): void {
  const path = join(root, rel);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}

/** A sparse file over the 40 MiB floor: costs no disk. */
function writeAddon(rel: string, bytes = 41 * 1024 * 1024): void {
  write(rel, '');
  truncateSync(join(root, rel), bytes);
}

function seedRepo(): void {
  writeAddon(`packages/core/${LINUX_ADDON}`);
  for (const marker of LINUX_CUDA_HEADER_MARKERS) write(`packages/core/include/${marker}`);
  write('packages/dashboard/web/index.html');
  write(`packages/dashboard/web/${pdfjsBase()}/${PDFJS_WORKER}`);
  write('packages/desktop/dist/main/index.js');
  write('packages/desktop/dist/preload/index.cjs');
  write('packages/desktop/dist/preload/frame.cjs');
}

function seedAppRuntime(appDir: string): void {
  for (const rel of LINUX_APP_RUNTIME_FILES) write(`${appDir}/${rel}`);
  for (const rel of LINUX_APP_RUNTIME_DIRS) write(`${appDir}/${rel}/asset`);
}

function seedPackagedApp(): string {
  write('app/portato', '#!/bin/sh\n');
  writeAddon(`app/resources/native/${LINUX_ADDON}`, 1024);
  for (const marker of LINUX_CUDA_HEADER_MARKERS) write(`app/resources/native/include/${marker}`);
  seedAppRuntime('app/resources/app');
  write('app/resources/app/package.json', JSON.stringify({ version: '0.0.26' }));
  return join(root, 'app');
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'mlx-linux-payload-'));
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

describe('resolveLinuxPayload', () => {
  it('returns the addon, the header trees beside it, the SPA and the app', () => {
    seedRepo();
    expect(resolveLinuxPayload(root)).toEqual({
      addon: join(root, 'packages', 'core', LINUX_ADDON),
      includeDir: join(root, 'packages', 'core', 'include'),
      wwwRoot: join(root, 'packages', 'dashboard', 'web'),
      appDir: join(root, 'packages', 'desktop'),
    });
  });

  it('refuses a missing addon', () => {
    seedRepo();
    rmSync(join(root, 'packages', 'core', LINUX_ADDON));
    expect(() => resolveLinuxPayload(root)).toThrow(/Missing native artifact/);
  });

  it('refuses an addon under the size floor', () => {
    seedRepo();
    writeAddon(`packages/core/${LINUX_ADDON}`, 1024);
    expect(() => resolveLinuxPayload(root)).toThrow(/under the \d+-byte floor/);
  });

  it.each(LINUX_CUDA_HEADER_MARKERS)('refuses a header tree without %s', (marker) => {
    seedRepo();
    rmSync(join(root, 'packages', 'core', 'include', marker));
    expect(() => resolveLinuxPayload(root)).toThrow(new RegExp(`missing ${marker.replaceAll('/', '\\/')}`));
  });

  it('refuses a missing header tree directory', () => {
    seedRepo();
    rmSync(join(root, 'packages', 'core', 'include', 'cutlass'), { recursive: true });
    expect(() => resolveLinuxPayload(root)).toThrow(/Missing NVRTC header tree/);
  });

  it('refuses a missing SPA', () => {
    seedRepo();
    rmSync(join(root, 'packages', 'dashboard', 'web', 'index.html'));
    expect(() => resolveLinuxPayload(root)).toThrow(/Dashboard SPA not built/);
  });

  it.each(['main/index.js', 'preload/index.cjs', 'preload/frame.cjs'])('refuses a missing dist/%s', (rel) => {
    seedRepo();
    rmSync(join(root, 'packages', 'desktop', 'dist', rel));
    expect(() => resolveLinuxPayload(root)).toThrow(PayloadError);
  });
});

describe('assertLinuxAppRuntimeAssets', () => {
  it('accepts a staged app with the Linux addons and pdfjs assets', () => {
    seedAppRuntime('stage');
    expect(() => assertLinuxAppRuntimeAssets(join(root, 'stage'))).not.toThrow();
  });

  it('names every missing or empty asset', () => {
    seedAppRuntime('stage');
    rmSync(join(root, 'stage', LINUX_APP_RUNTIME_FILES[0]));
    write(`stage/${LINUX_APP_RUNTIME_FILES[1]}`, '');
    rmSync(join(root, 'stage', LINUX_APP_RUNTIME_DIRS[0]), { recursive: true });
    expect(() => assertLinuxAppRuntimeAssets(join(root, 'stage'))).toThrow(
      new RegExp(
        [LINUX_APP_RUNTIME_FILES[0], `${LINUX_APP_RUNTIME_FILES[1]} \\(empty\\)`, LINUX_APP_RUNTIME_DIRS[0]]
          .map((part) => part.replaceAll('/', '\\/'))
          .join('[\\s\\S]*'),
      ),
    );
  });
});

describe('readPackagedLinuxApp', () => {
  it('reads the stamped version back from a packaged app', () => {
    expect(readPackagedLinuxApp(seedPackagedApp())).toEqual({ version: '0.0.26' });
  });

  it('refuses a directory that is not a packaged app', () => {
    const app = seedPackagedApp();
    rmSync(join(app, 'portato'));
    expect(() => readPackagedLinuxApp(app)).toThrow(/is not a packaged Portato Linux app/);
  });

  it('refuses a packaged app without its NVRTC headers', () => {
    const app = seedPackagedApp();
    rmSync(join(app, 'resources', 'native', 'include', LINUX_CUDA_HEADER_MARKERS[1]));
    expect(() => readPackagedLinuxApp(app)).toThrow(/Packaged NVRTC headers are missing/);
  });

  it('refuses a packaged app without a string version', () => {
    const app = seedPackagedApp();
    write('app/resources/app/package.json', '{}');
    expect(() => readPackagedLinuxApp(app)).toThrow(/has no string version/);
  });
});
