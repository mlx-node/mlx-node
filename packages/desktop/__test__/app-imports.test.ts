/**
 * A bundle chunk has a hashed name, so no fixed file list names it. A packaged app that lost one passes every
 * list-based check and fails only when the process that imports it starts: the Control Panel on a user's machine.
 */

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { brokenAppImports } from '../scripts/app-imports.js';
import { APP_RUNTIME_DIRS } from '../scripts/app-layout.js';
import { assertLinuxAppRuntimeAssets, LINUX_APP_RUNTIME_FILES } from '../scripts/linux-payload.js';
import { assertDarwinAppRuntimeAssets, DARWIN_APP_RUNTIME_FILES, PayloadError } from '../scripts/payload.js';
import { encodeMsixPartName, missingWindowsMsixEntries, packagedAppFiles } from '../scripts/windows-msix.js';
import {
  assertWindowsAppRuntimeAssets,
  WINDOWS_ADDON,
  WINDOWS_AGENT_FILES,
  WINDOWS_APP_RUNTIME_FILES,
  WINDOWS_NVRTC_RUNTIME_HEADERS,
} from '../scripts/windows-payload.js';

const CHUNK = 'dist/chunks/control-panel-D39WNLIr.js';

/** What rolldown emits: an entry that imports a chunk, which re-exports a shared chunk and lazy-loads another. */
const BUNDLE: Record<string, string> = {
  'dist/control-panel/index.js': `import { start } from "../chunks/control-panel-D39WNLIr.js";\nstart();\n`,
  [CHUNK]: `export * from "./shared-Bq1.js";\nexport const start = () => import("./lazy-Cx2.js");\n`,
  'dist/chunks/shared-Bq1.js': 'export const shared = 1;\n',
  'dist/chunks/lazy-Cx2.js': 'export {};\n',
  'dist/preload/index.cjs': `const { ipcRenderer } = require("electron");\n`,
};

const CHECKS = [
  ['macOS', assertDarwinAppRuntimeAssets],
  ['Linux', assertLinuxAppRuntimeAssets],
  ['Windows', assertWindowsAppRuntimeAssets],
] as const;

let root: string;
let app: string;

function write(relative: string, contents: string): void {
  const path = join(app, relative);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, contents);
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'mlx-app-imports-'));
  app = join(root, 'Portato-win32-arm64', 'resources', 'app');
  for (const file of new Set([...DARWIN_APP_RUNTIME_FILES, ...LINUX_APP_RUNTIME_FILES, ...WINDOWS_APP_RUNTIME_FILES])) {
    write(file, 'ok');
  }
  for (const dir of APP_RUNTIME_DIRS) write(`${dir}/sample`, 'asset');
  for (const [file, code] of Object.entries(BUNDLE)) write(file, code);
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

describe('the packaged app check', () => {
  it.each(CHECKS)('%s accepts a bundle that holds every file its scripts import', (_, check) => {
    expect(brokenAppImports(app)).toEqual([]);
    expect(() => check(app)).not.toThrow();
  });

  it.each(CHECKS)('%s refuses a bundle that lost the Control Panel chunk', (_, check) => {
    rmSync(join(app, CHUNK));
    expect(() => check(app)).toThrow(PayloadError);
    expect(() => check(app)).toThrow(
      'dist/control-panel/index.js imports ../chunks/control-panel-D39WNLIr.js, which is not a file in the app',
    );
  });

  it.each([
    ['a re-export', 'dist/chunks/shared-Bq1.js', './shared-Bq1.js'],
    ['an import()', 'dist/chunks/lazy-Cx2.js', './lazy-Cx2.js'],
  ])('follows %s', (_, lost, specifier) => {
    rmSync(join(app, lost));
    expect(brokenAppImports(app)).toEqual([`${CHUNK} imports ${specifier}, which is not a file in the app`]);
  });

  it('refuses a script that does not parse, and an import that leaves the app', () => {
    write(CHUNK, 'export const start = (');
    write('dist/chunks/shared-Bq1.js', 'export * from "../../../outside.js";\n');
    writeFileSync(join(root, 'Portato-win32-arm64', 'resources', 'outside.js'), 'export {};\n');
    const problems = brokenAppImports(app);
    expect(problems).toHaveLength(2);
    expect(problems[0]).toContain(`${CHUNK} does not parse:`);
    expect(problems[1]).toBe('dist/chunks/shared-Bq1.js imports ../../../outside.js, which is not a file in the app');
  });
});

describe('the MSIX member check', () => {
  const runtimeFiles = [WINDOWS_ADDON];
  const outside = [
    'AppxManifest.xml',
    'resources.pri',
    'Assets/StoreLogo.png',
    'Assets/Square44x44Logo.png',
    'Assets/Square71x71Logo.png',
    'Assets/Square150x150Logo.png',
    'Assets/Wide310x150Logo.png',
    'Assets/Square310x310Logo.png',
    'Assets/SplashScreen.png',
    'app/Portato.exe',
    ...WINDOWS_NVRTC_RUNTIME_HEADERS.map((header) => `app/resources/native/include/${header}`),
    'app/resources/www/index.html',
    `app/resources/native/${WINDOWS_ADDON}`,
    ...WINDOWS_AGENT_FILES.map((file) => `app/resources/native/${file}`),
  ];
  const membersOf = (appFiles: readonly string[]): string[] =>
    [...outside, ...appFiles.map((file) => `app/resources/app/${file}`)].map(encodeMsixPartName);

  it('accepts an MSIX holding every file of the packaged resources/app', () => {
    const appFiles = packagedAppFiles(join(root, 'Portato-win32-arm64'));
    expect(appFiles).toContain(CHUNK);
    expect(missingWindowsMsixEntries(membersOf(appFiles), runtimeFiles, appFiles)).toEqual([]);
  });

  it('refuses an MSIX that lost a chunk the packaged app holds', () => {
    const appFiles = packagedAppFiles(join(root, 'Portato-win32-arm64'));
    const members = membersOf(appFiles.filter((file) => file !== CHUNK));
    expect(missingWindowsMsixEntries(members, runtimeFiles, appFiles)).toEqual([`app/resources/app/${CHUNK}`]);
  });
});
