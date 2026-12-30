/**
 * What the staged app holds, and the rules its bundle keeps.
 *
 * `stageApp` bundles every APP_ENTRIES file from the workspace packages' `dist`, copies the few packages a bundler
 * cannot carry, and refuses a bundle that breaks a layout rule. These tests drive it over CONSTRUCTED fixture
 * workspaces and assert on the staged output. Nothing below reads the installed repo tree except the dashboard skills,
 * whose manifest is the contract the staged copy must satisfy.
 *
 * `runtimeClosure` still decides what gets copied: the kept packages' closure. Its exclusions were found by running
 * the release gate or measuring the artifact rather than by reading code:
 *
 *  - `@mlx-node/core-*` is napi's published prebuilt. Staging it shipped the 239 MB native payload a second time
 *    (993 MB total) even though nothing loads it.
 *  - The cloud-LLM provider SDKs a dependency once dragged in were 114 MB of an app that exists to run models
 *    locally, reachable only from a code path this app never runs.
 */

import { spawnSync } from 'node:child_process';
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { loadManifest, readBundleFile, readChatSkill } from '../../dashboard/src/chat/skills/manifest.js';
import { brokenAppImports } from '../scripts/app-imports.js';
import {
  APP_FRAME_PRELOAD,
  APP_KEPT_PACKAGES,
  APP_MAX_FILES,
  APP_RUNTIME_FILES,
  GENUI_ADDON_FILES,
} from '../scripts/app-layout.js';
import {
  assertAppFileBudget,
  countFiles,
  genuiAddonFile,
  isNonRuntimeFile,
  LINUX_RUNTIME_BUILD_FILES,
  pruneExcludedNested,
  RUNTIME_BUILD_FILES,
  runtimeBuildFiles,
  runtimeClosure,
  scopeCoreNativeOverride,
  stageApp,
  stageRuntimeBuildFiles,
  WINDOWS_RUNTIME_BUILD_FILES,
  workspaceShipEntries,
} from '../scripts/stage-app.js';
import { APP_NAME } from '../src/app-name.js';

interface SeedDeps {
  dependencies?: Record<string, string>;
  optionalDependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
}

function write(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, text);
}

/** A registry package under `<root>/node_modules/<name>`, manifest and entry point included. */
function seedPkg(root: string, name: string, deps: SeedDeps = {}): void {
  const dir = join(root, 'node_modules', name);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name, version: '1.0.0', main: 'index.js', ...deps }));
  writeFileSync(join(dir, 'index.js'), `module.exports = { name: ${JSON.stringify(name)} };`);
}

/** A workspace package under `<root>/packages/<dir>` — where `@mlx-node/*` names resolve. */
function seedWorkspace(root: string, dir: string, name: string, deps: SeedDeps = {}): void {
  const pkgDir = join(root, 'packages', dir);
  mkdirSync(join(pkgDir, 'dist'), { recursive: true });
  writeFileSync(join(pkgDir, 'package.json'), JSON.stringify({ name, version: '1.0.0', files: ['dist'], ...deps }));
  writeFileSync(join(pkgDir, 'dist', 'index.js'), 'export {};');
}

/** The provider-SDK names the exclusion rule must both drop and report. */
const SDK_ROOTS = [
  '@anthropic-ai/sdk',
  '@aws-sdk/client-bedrock-runtime',
  '@google/genai',
  '@smithy/node-http-handler',
  'openai',
];

/**
 * One fixture workspace covering the whole dashboard-side graph: the three
 * workspace roots, an external root, an agent-SDK-like package declaring every
 * provider SDK (all five are seeded — the dashboard closure must refuse them
 * by name, and the CLI reuse of this graph needs them resolvable), a
 * platform-gated napi optional, and a devDependency that must never be queued.
 */
function seedDashboardGraph(root: string): string[] {
  seedWorkspace(root, 'dashboard', '@mlx-node/dashboard', {
    dependencies: { tokenizers: '1.0.0', other: '1.0.0' },
  });
  seedWorkspace(root, 'server', '@mlx-node/server', {
    dependencies: { 'agent-sdk': '1.0.0' },
    optionalDependencies: {
      '@mlx-node/core-darwin-arm64': '1.0.0',
      'platform-only-optional': '1.0.0',
    },
  });
  seedWorkspace(root, 'lm', '@mlx-node/lm');
  // All five SDKs are seeded, not just referenced: the dashboard closure must
  // refuse them by name before resolution, but the CLI test reuses this graph
  // with `@mlx-node/cli` in the roots, where the exclusion is switched off and
  // every one of them has to resolve. `openai` alone gets a dependency, so the
  // walk-not-deny-list half of the rule has a subtree to shed.
  seedPkg(root, 'openai', { dependencies: { zod: '1.0.0' } });
  for (const name of SDK_ROOTS.filter((n) => n !== 'openai')) seedPkg(root, name);
  seedPkg(root, 'agent-sdk', {
    dependencies: Object.fromEntries(SDK_ROOTS.map((name) => [name, '1.0.0'])),
  });
  seedPkg(root, 'tokenizers');
  seedPkg(root, 'other');
  seedPkg(root, 'zod');
  // A devDependency of a staged package: installable, never part of a runtime
  // closure.
  seedPkg(root, 'electron-updater', { devDependencies: { 'app-builder-lib': '1.0.0' } });
  seedPkg(root, 'app-builder-lib');
  return ['@mlx-node/dashboard', '@mlx-node/server', '@mlx-node/lm', 'electron-updater'];
}

const ALL_BUILD_FILES = [
  ...new Set([...RUNTIME_BUILD_FILES, ...WINDOWS_RUNTIME_BUILD_FILES, ...LINUX_RUNTIME_BUILD_FILES]),
];

/** `node_modules/@mlx-node/<dir>` links to `packages/<dir>`, as Yarn lays a workspace out. */
function linkWorkspace(root: string, dir: string): void {
  mkdirSync(join(root, 'node_modules', '@mlx-node'), { recursive: true });
  symlinkSync(join(root, 'packages', dir), join(root, 'node_modules', '@mlx-node', dir), 'junction');
}

/**
 * A workspace shaped like the real one where staging looks: every APP_ENTRIES file, the three pinned dashboard
 * modules with the files they look up, an updater MAIN bundles, and the kept packages with their platform `.node`
 * packages, prune specimens, a prebuilt that must not ship, and pdfjs files clairic-pdf never loads.
 */
function seedApp(root: string): void {
  const desktop = join(root, 'packages', 'desktop');
  write(
    join(desktop, 'package.json'),
    JSON.stringify({
      name: '@mlx-node/desktop',
      version: '0.0.7',
      productName: 'mlx-node',
      autoUpdates: true,
      dependencies: {
        '@1password/sdk': '1.0.0',
        '@mlx-node/dashboard': '*',
        '@mlx-node/genui': '*',
        '@mlx-node/lm': '*',
        'electron-updater': '1.0.0',
      },
      devDependencies: { 'app-builder-lib': '1.0.0' },
    }),
  );
  write(join(desktop, 'dist', 'shared.js'), "export const shared = 'shared';\n");
  write(
    join(desktop, 'dist', 'main', 'index.js'),
    "import { app } from 'electron';\nimport updater from 'electron-updater';\nimport { shared } from '../shared.js';\nexport default [app, updater.autoUpdater, shared];\n",
  );
  write(
    join(desktop, 'dist', 'control-panel', 'index.js'),
    "import { startRuntime } from '@mlx-node/dashboard';\nimport { shared } from '../shared.js';\nexport const located = startRuntime(shared);\nexport const genui = () => import('@mlx-node/genui');\n",
  );
  write(
    join(desktop, 'dist', 'inference', 'index.js'),
    "import { getRuntimeCapabilities } from '@mlx-node/core';\nimport { renderClairicDocuments } from '@mlx-node/lm';\nexport default [getRuntimeCapabilities, renderClairicDocuments];\n",
  );
  write(
    join(desktop, 'dist', 'onepassword', 'index.js'),
    "export const load = async () => (await import('@1password/sdk')).default;\n",
  );
  write(join(desktop, 'dist', 'preload', 'index.cjs'), "require('electron');\n");
  write(join(desktop, 'dist', 'preload', 'index.d.cts'), 'export {};\n');
  write(join(desktop, 'dist', 'preload', 'frame.cjs'), "require('electron');\n");
  write(join(desktop, 'dist', 'preload', 'frame.d.cts'), 'export {};\n');
  for (const name of ALL_BUILD_FILES) write(join(desktop, 'build', name), name);
  write(join(desktop, 'build', 'make-icons.ts'), 'export {};\n');

  const cli = join(root, 'packages', 'cli');
  write(
    join(cli, 'package.json'),
    JSON.stringify({
      name: '@mlx-node/cli',
      version: '0.0.7',
      files: ['dist', 'assets'],
      dependencies: { '@mlx-node/lm': '*' },
    }),
  );
  write(
    join(cli, 'dist', 'commands', 'delegate.js'),
    "export const delegateProfileUrl = () => new URL('../../assets/mlx-delegate.md', import.meta.url).href;\n",
  );
  write(join(cli, 'assets', 'mlx-delegate.md'), '---\nname: mlx-delegate\n---\n');
  write(
    join(cli, 'dist', 'cli.js'),
    "#!/usr/bin/env node\nimport pkg from '../package.json' with { type: 'json' };\nimport { delegateProfileUrl } from './commands/delegate.js';\nconst { renderClairicDocuments } = await import('@mlx-node/lm');\nexport default [pkg.version, delegateProfileUrl(), renderClairicDocuments];\n",
  );

  const dashboard = join(root, 'packages', 'dashboard');
  write(
    join(dashboard, 'package.json'),
    JSON.stringify({
      name: '@mlx-node/dashboard',
      version: '0.0.7',
      files: ['dist', 'skills', 'web'],
      exports: { '.': './dist/index.js' },
      dependencies: { '@napi-rs/keyring': '1.0.0' },
    }),
  );
  write(join(dashboard, 'dist', 'index.js'), "export { startRuntime } from './runtime.js';\n");
  write(
    join(dashboard, 'dist', 'runtime.js'),
    [
      "import { readFileSync } from 'node:fs';",
      "import { serviceScripts } from './chat/service.js';",
      "import { skillsDir } from './chat/skills/manifest.js';",
      'export function startRuntime(shared) {',
      "  const { version } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));",
      "  const worker = new URL('./worker/db-worker.js', import.meta.url).href;",
      '  return { shared, version, worker, scripts: serviceScripts(), skills: skillsDir() };',
      '}',
      '',
    ].join('\n'),
  );
  write(
    join(dashboard, 'dist', 'chat', 'service.js'),
    "export const serviceScripts = () => [new URL('./web/server.js', import.meta.url).href, new URL('./gmail/server.js', import.meta.url).href, new URL('./imessage/server.js', import.meta.url).href, new URL('./github/server.js', import.meta.url).href, new URL('./browser/server.js', import.meta.url).href, new URL('./logins/server.js', import.meta.url).href, new URL('./personal/server.js', import.meta.url).href];\nexport const secrets = () => import('@napi-rs/keyring');\n",
  );
  write(
    join(dashboard, 'dist', 'chat', 'skills', 'manifest.js'),
    "export const skillsDir = () => new URL('../../../skills/', import.meta.url).href;\n",
  );
  for (const file of [
    'worker/db-worker.js',
    'chat/web/server.js',
    'chat/gmail/server.js',
    'chat/imessage/server.js',
    'chat/github/server.js',
    'chat/browser/server.js',
    'chat/logins/server.js',
    'chat/personal/server.js',
  ]) {
    write(join(dashboard, 'dist', file), 'export {};\n');
  }
  write(join(dashboard, 'skills', 'manifest.json'), '{}\n');
  write(join(dashboard, 'web', 'index.html'), '<!doctype html>\n');

  const lm = join(root, 'packages', 'lm');
  write(
    join(lm, 'package.json'),
    JSON.stringify({
      name: '@mlx-node/lm',
      version: '0.0.7',
      files: ['dist', 'src'],
      exports: { '.': './dist/index.js' },
      dependencies: { '@mlx-node/core': '*', 'pdfjs-dist': '1.0.0' },
    }),
  );
  write(join(lm, 'dist', 'index.js'), "export { renderClairicDocuments } from './clairic-pdf.js';\n");
  write(
    join(lm, 'dist', 'clairic-pdf.js'),
    "import { createRequire } from 'node:module';\nexport function renderClairicDocuments() {\n  const require = createRequire(import.meta.url);\n  return [require('@napi-rs/canvas'), require.resolve('pdfjs-dist/package.json')];\n}\n",
  );

  const core = join(root, 'packages', 'core');
  write(
    join(core, 'package.json'),
    JSON.stringify({
      name: '@mlx-node/core',
      version: '0.0.7',
      main: 'index.cjs',
      files: ['index.cjs', 'index.d.cts'],
      optionalDependencies: { '@mlx-node/core-darwin-arm64': '0.0.7' },
    }),
  );
  write(
    join(core, 'index.cjs'),
    'const preset = process.env.NAPI_RS_NATIVE_LIBRARY_PATH;\nmodule.exports.getRuntimeCapabilities = () => process.env.NAPI_RS_NATIVE_LIBRARY_PATH ?? preset;\n',
  );
  write(join(core, 'index.d.cts'), 'export {};\n');
  write(join(core, 'src', 'lib.rs'), '');
  seedPkg(root, '@mlx-node/core-darwin-arm64');

  // As the real package: its `files` holds a `*.node` glob, and every target's addon sits beside the loader.
  const genui = join(root, 'packages', 'genui');
  write(
    join(genui, 'package.json'),
    JSON.stringify({
      name: '@mlx-node/genui',
      version: '0.0.7',
      private: true,
      main: './index.cjs',
      files: ['index.cjs', 'index.d.cts', 'types.d.ts', '*.node'],
    }),
  );
  write(join(genui, 'index.cjs'), "module.exports = require('./mlx-genui.darwin-arm64.node');\n");
  write(join(genui, 'index.d.cts'), 'export {};\n');
  write(join(genui, 'types.d.ts'), 'export {};\n');
  for (const file of Object.values(GENUI_ADDON_FILES)) write(join(genui, file), file);

  for (const dir of ['desktop', 'cli', 'dashboard', 'lm', 'core', 'genui']) linkWorkspace(root, dir);

  seedPkg(root, 'electron-updater', { devDependencies: { 'app-builder-lib': '1.0.0' } });
  seedPkg(root, 'app-builder-lib');

  seedPkg(root, '@napi-rs/keyring', {
    optionalDependencies: { '@napi-rs/keyring-darwin-arm64': '1.0.0', '@napi-rs/keyring-linux-x64-gnu': '1.0.0' },
  });
  const keyring = join(root, 'node_modules', '@napi-rs', 'keyring');
  write(join(keyring, 'index.d.ts'), 'export {};\n');
  write(join(keyring, 'docs', 'guide.md'), 'guide\n');
  write(join(keyring, 'node_modules', 'openai', 'package.json'), JSON.stringify({ name: 'openai' }));
  seedPkg(root, '@napi-rs/keyring-darwin-arm64');
  for (const slice of ['keyring.darwin-arm64.node', 'keyring.darwin-universal.node']) {
    write(join(root, 'node_modules', '@napi-rs', 'keyring-darwin-arm64', slice), slice);
  }
  seedPkg(root, '@napi-rs/canvas', { optionalDependencies: { '@napi-rs/canvas-darwin-arm64': '1.0.0' } });
  seedPkg(root, '@napi-rs/canvas-darwin-arm64');
  write(join(root, 'node_modules', '@napi-rs', 'canvas-darwin-arm64', 'skia.darwin-arm64.node'), 'skia');

  // The 1Password SDK: kept whole, with its WASM core read from beside the core's own file.
  seedPkg(root, '@1password/sdk', { dependencies: { '@1password/sdk-core': '1.0.0' } });
  seedPkg(root, '@1password/sdk-core');
  write(join(root, 'node_modules', '@1password', 'sdk-core', 'nodejs', 'core_bg.wasm'), 'wasm');

  seedPkg(root, 'pdfjs-dist', { optionalDependencies: { '@napi-rs/canvas': '1.0.0' } });
  const pdfjs = join(root, 'node_modules', 'pdfjs-dist');
  for (const file of [
    'LICENSE',
    'legacy/build/pdf.mjs',
    'legacy/build/pdf.worker.mjs',
    'legacy/build/pdf.min.mjs',
    'cmaps/Adobe-GB1-UCS2.bcmap',
    'standard_fonts/LiberationSans-Regular.ttf',
    'wasm/openjpeg.wasm',
    'web/pdf_viewer.mjs',
    'types/src/display/api.d.ts',
  ]) {
    write(join(pdfjs, file), file);
  }
}

/** Package names directly under `node_modules`, `@scope/name` included. */
function packagesIn(nodeModules: string): string[] {
  return readdirSync(nodeModules)
    .flatMap((name) =>
      name.startsWith('@') ? readdirSync(join(nodeModules, name)).map((n) => `${name}/${n}`) : [name],
    )
    .sort();
}

/** Regular files under `dir`, as sorted `/`-joined relative paths. */
function filesUnder(dir: string): string[] {
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => relative(dir, join(entry.parentPath, entry.name)).split(sep).join('/'))
    .sort();
}

describe('stageApp', () => {
  let root: string;
  let stage: string;
  beforeEach(() => {
    root = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-stage-app-')));
    stage = join(root, 'out', 'app');
    seedApp(root);
  });
  afterEach(() => {
    rmSync(root, { recursive: true, force: true });
  });

  it('bundles every entry, and each self-locating module finds its files inside the app', async () => {
    const staged = await stageApp({ repoRoot: root, stageDir: stage });

    for (const file of APP_RUNTIME_FILES) expect(existsSync(join(stage, file)), file).toBe(true);
    expect(readdirSync(join(stage, 'dist', 'chunks')).length).toBeGreaterThan(0);
    // Every file under dist is the bundle's but the two preloads, which are copied as tsc emits them.
    expect(staged.bundleFiles).toBe(filesUnder(join(stage, 'dist')).length - 2);
    expect(existsSync(join(stage, 'dist', 'preload', 'index.d.cts'))).toBe(false);
    expect(readFileSync(join(stage, APP_FRAME_PRELOAD), 'utf8')).toBe("require('electron');\n");
    expect(existsSync(join(stage, 'dist', 'preload', 'frame.d.cts'))).toBe(false);

    // Run the staged Control Panel entry: runtime.js, chat/service.js and chat/skills/manifest.js report what their
    // `new URL(…, import.meta.url)` lookups resolve to from where the bundle put them.
    const run = spawnSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `const m = await import(${JSON.stringify(pathToFileURL(join(stage, 'dist', 'control-panel', 'index.js')).href)}); process.stdout.write(JSON.stringify(m.located));`,
      ],
      { encoding: 'utf8' },
    );
    expect(run.stderr).toBe('');
    const located = JSON.parse(run.stdout) as {
      shared: string;
      version: string;
      worker: string;
      scripts: string[];
      skills: string;
    };
    expect(located.shared).toBe('shared');
    // `../package.json` from dist/runtime.js is the app manifest.
    expect(located.version).toBe('0.0.7');
    expect(fileURLToPath(located.worker)).toBe(join(stage, 'dist', 'worker', 'db-worker.js'));
    expect(located.scripts.map((url) => fileURLToPath(url))).toEqual([
      join(stage, 'dist', 'chat', 'web', 'server.js'),
      join(stage, 'dist', 'chat', 'gmail', 'server.js'),
      join(stage, 'dist', 'chat', 'imessage', 'server.js'),
      join(stage, 'dist', 'chat', 'github', 'server.js'),
      join(stage, 'dist', 'chat', 'browser', 'server.js'),
      join(stage, 'dist', 'chat', 'logins', 'server.js'),
      join(stage, 'dist', 'chat', 'personal', 'server.js'),
    ]);
    expect(fileURLToPath(located.skills)).toBe(join(stage, 'skills') + sep);
  });

  it('emits a bundle the packaged-app import check accepts, and that names a chunk it loses', async () => {
    await stageApp({ repoRoot: root, stageDir: stage });
    expect(brokenAppImports(stage)).toEqual([]);

    const entry = readFileSync(join(stage, 'dist', 'control-panel', 'index.js'), 'utf8');
    const chunk = readdirSync(join(stage, 'dist', 'chunks')).find((name) => entry.includes(`../chunks/${name}`));
    expect(chunk).toBeDefined();
    rmSync(join(stage, 'dist', 'chunks', chunk!));
    expect(brokenAppImports(stage)).toContain(
      `dist/control-panel/index.js imports ../chunks/${chunk}, which is not a file in the app`,
    );
  });

  it('ships only the kept packages: pdfjs-dist cut to what clairic-pdf loads, core patched, prebuilt and nested SDK out', async () => {
    const staged = await stageApp({ repoRoot: root, stageDir: stage });
    const modules = join(stage, 'node_modules');

    const kept = [
      '@1password/sdk',
      '@1password/sdk-core',
      '@mlx-node/core',
      '@mlx-node/genui',
      '@napi-rs/canvas',
      '@napi-rs/canvas-darwin-arm64',
      '@napi-rs/keyring',
      '@napi-rs/keyring-darwin-arm64',
      'pdfjs-dist',
    ];
    expect(packagesIn(modules)).toEqual(kept);
    expect(staged.keptPackages).toEqual(kept);
    expect(Object.keys(APP_KEPT_PACKAGES).every((name) => kept.includes(name))).toBe(true);

    expect(filesUnder(join(modules, 'pdfjs-dist'))).toEqual([
      'LICENSE',
      'cmaps/Adobe-GB1-UCS2.bcmap',
      'legacy/build/pdf.mjs',
      'legacy/build/pdf.worker.mjs',
      'package.json',
      'standard_fonts/LiberationSans-Regular.ttf',
      'wasm/openjpeg.wasm',
    ]);
    expect(filesUnder(join(modules, '@mlx-node', 'core'))).toEqual(['index.cjs', 'package.json']);
    // The loader and the one addon of the target, never the other targets' addons.
    expect(filesUnder(join(modules, '@mlx-node', 'genui'))).toEqual([
      'index.cjs',
      'mlx-genui.darwin-arm64.node',
      'package.json',
    ]);
    expect(readFileSync(join(stage, 'dist', 'control-panel', 'index.js'), 'utf8')).toContain(
      'import("@mlx-node/genui")',
    );
    // The SDK's WASM core is loaded by path from beside its own file: it ships as files, never bundled.
    expect(filesUnder(join(modules, '@1password', 'sdk-core'))).toEqual([
      'index.js',
      'nodejs/core_bg.wasm',
      'package.json',
    ]);
    expect(readFileSync(join(stage, 'dist', 'onepassword', 'index.js'), 'utf8')).toContain('import("@1password/sdk")');
    expect(readFileSync(join(modules, '@mlx-node', 'core', 'index.cjs'), 'utf8')).toContain(
      '(process.env.MLX_CORE_NATIVE_LIBRARY_PATH || process.env.NAPI_RS_NATIVE_LIBRARY_PATH)',
    );
    // Whatever a kept native package ships, ships: foreign `.node` slices included.
    expect(filesUnder(join(modules, '@napi-rs', 'keyring-darwin-arm64')).filter((f) => f.endsWith('.node'))).toEqual([
      'keyring.darwin-arm64.node',
      'keyring.darwin-universal.node',
    ]);

    expect(existsSync(join(modules, '@napi-rs', 'keyring', 'docs'))).toBe(false);
    expect(existsSync(join(modules, '@napi-rs', 'keyring', 'index.d.ts'))).toBe(false);
    expect(staged.prunedDirs).toBe(1);
    expect(staged.prunedFiles).toBe(2);
    expect(staged.prunedNested).toEqual(['openai']);
    expect(staged.excludedPrebuilt).toEqual(['@mlx-node/core-darwin-arm64']);
    expect(staged.skippedOptional).toEqual(['@napi-rs/keyring-linux-x64-gnu']);

    // Bundled, so not shipped as files; the SPA ships as Resources/www, not inside the app.
    expect(existsSync(join(modules, 'electron-updater'))).toBe(false);
    expect(existsSync(join(stage, 'web'))).toBe(false);
    expect(staged.fileCount).toBe(countFiles(stage));
  });

  it.each([undefined, false, true])(
    'writes the app manifest: APP_NAME, the desktop version, updates only when the packager signs (%s)',
    async (autoUpdates) => {
      await stageApp({ repoRoot: root, stageDir: stage, autoUpdates });
      const manifest = JSON.parse(readFileSync(join(stage, 'package.json'), 'utf-8')) as Record<string, unknown>;
      expect(manifest).toEqual({
        name: '@mlx-node/desktop',
        productName: APP_NAME,
        version: '0.0.7',
        private: true,
        type: 'module',
        main: 'dist/main/index.js',
        autoUpdates: autoUpdates === true,
      });
    },
  );

  it.each([
    ['darwin', RUNTIME_BUILD_FILES],
    ['win32', WINDOWS_RUNTIME_BUILD_FILES],
    ['linux', LINUX_RUNTIME_BUILD_FILES],
  ] as const)('stages the %s runtime icons', async (platform, files) => {
    await stageApp({ repoRoot: root, stageDir: stage, platform });
    expect(readdirSync(join(stage, 'build')).sort()).toEqual([...files].sort());
  });

  it.each(['darwin', 'win32', 'linux'] as const)('copies the %s genui addon beside its loader', async (platform) => {
    await stageApp({ repoRoot: root, stageDir: stage, platform });
    const genui = join(stage, 'node_modules', '@mlx-node', 'genui');
    expect(filesUnder(genui).filter((file) => file.endsWith('.node'))).toEqual([GENUI_ADDON_FILES[platform]]);
    expect(genuiAddonFile(platform)).toBe(GENUI_ADDON_FILES[platform]);
  });

  it('refuses to stage without the genui addon of the target, naming the build that makes it', async () => {
    const addon = join(root, 'packages', 'genui', GENUI_ADDON_FILES.linux);
    rmSync(addon);
    await expect(stageApp({ repoRoot: root, stageDir: stage, platform: 'linux' })).rejects.toThrow(
      `Missing the genui addon ${addon}. Run: yarn build:native`,
    );
  });

  it('stages the dashboard skills bundle so that the dashboard bundle check accepts it', async () => {
    const skillsDir = join(root, 'packages', 'dashboard', 'skills');
    rmSync(skillsDir, { recursive: true, force: true });
    cpSync(join(import.meta.dirname, '..', '..', 'dashboard', 'skills'), skillsDir, { recursive: true });

    await stageApp({ repoRoot: root, stageDir: stage });

    const skills = join(stage, 'skills');
    expect(readChatSkill(skills).length).toBeGreaterThan(0);
    const manifest = loadManifest(skills);
    expect(Object.keys(manifest.bundles).length).toBeGreaterThan(0);
    for (const [id, bundle] of Object.entries(manifest.bundles)) {
      for (const file of bundle.files) {
        expect(readBundleFile(skills, bundle, file).length, `${id}/${file.path}`).toBe(file.bytes);
      }
    }
  });

  it.each([
    ["import { getRuntimeCapabilities } from '@mlx-node/core';\nexport default getRuntimeCapabilities;\n"],
    ["export const later = () => import('@mlx-node/core');\n"],
  ])('refuses a MAIN that reaches the native addon: %s', async (main) => {
    write(join(root, 'packages', 'desktop', 'dist', 'main', 'index.js'), main);
    await expect(stageApp({ repoRoot: root, stageDir: stage })).rejects.toThrow(
      'dist/main/index.js reaches @mlx-node/core',
    );
  });

  it.each(['browser', 'imessage', 'github'])(
    'refuses a chat/%s/server entry that reaches the native addon',
    async (server) => {
      write(
        join(root, 'packages', 'dashboard', 'dist', 'chat', server, 'server.js'),
        "import { getRuntimeCapabilities } from '@mlx-node/core';\nexport default getRuntimeCapabilities;\n",
      );
      await expect(stageApp({ repoRoot: root, stageDir: stage })).rejects.toThrow(
        `dist/chat/${server}/server.js reaches @mlx-node/core`,
      );
    },
  );

  it('refuses a bundled module that reads its own location without a rule for where it lands', async () => {
    write(
      join(root, 'packages', 'dashboard', 'dist', 'index.js'),
      "export { startRuntime } from './runtime.js';\nexport const assets = new URL('./assets/', import.meta.url);\n",
    );
    await expect(stageApp({ repoRoot: root, stageDir: stage })).rejects.toThrow(
      'packages/dashboard/dist/index.js reads its own location',
    );
  });

  it.each([
    // As in the real app: electron-updater reaches `debug`, which tries `supports-color` in a try/catch.
    ['on the build machine by chance', 'supports-color', true],
    ['not installed', 'missing-peer', false],
  ])('accepts a require() probe for a package %s, and the entry runs without it', async (_, peer, installed) => {
    const main = join(root, 'packages', 'desktop', 'dist', 'main', 'index.js');
    write(main, "import updater from 'electron-updater';\nexport const color = updater.color;\n");
    seedPkg(root, 'electron-updater', { dependencies: { debug: '1.0.0' } });
    write(join(root, 'node_modules', 'electron-updater', 'index.js'), "exports.color = require('debug').color;\n");
    seedPkg(root, 'debug');
    write(
      join(root, 'node_modules', 'debug', 'index.js'),
      `exports.color = 'none';\ntry {\n  exports.color = require('${peer}').name;\n} catch {}\n`,
    );
    if (installed) seedPkg(root, peer);

    await expect(stageApp({ repoRoot: root, stageDir: stage })).resolves.toMatchObject({ appDir: stage });

    rmSync(join(root, 'node_modules', peer), { recursive: true, force: true });
    const entry = pathToFileURL(join(stage, 'dist', 'main', 'index.js')).href;
    const run = spawnSync(
      process.execPath,
      ['--input-type=module', '-e', `process.stdout.write((await import(${JSON.stringify(entry)})).color);`],
      { encoding: 'utf8' },
    );
    expect(run.stderr).toBe('');
    expect(run.stdout).toBe('none');
  });

  it.each([
    ['at the top of a module', "exports.color = require('NAME').name;\n"],
    ['in a catch block', "try {\n  null.x;\n} catch {\n  exports.color = require('NAME').name;\n}\n"],
    ['in a try without a catch', "try {\n  exports.color = require('NAME').name;\n} finally {\n}\n"],
    [
      'in a function that outlives the try around it',
      "try {\n  exports.color = () => require('NAME').name;\n} catch {}\n",
    ],
    [
      'both probed and needed',
      "try {\n  exports.color = require('NAME').name;\n} catch {}\nexports.color ??= require('NAME').name;\n",
    ],
  ])('refuses a missing package that is require()d %s', async (_, source) => {
    write(
      join(root, 'packages', 'desktop', 'dist', 'main', 'index.js'),
      "import updater from 'electron-updater';\nexport const color = updater.color;\n",
    );
    seedPkg(root, 'electron-updater');
    for (const name of ['supports-color', 'missing-peer']) {
      write(join(root, 'node_modules', 'electron-updater', 'index.js'), source.replaceAll('NAME', name));
      await expect(stageApp({ repoRoot: root, stageDir: stage })).rejects.toThrow(
        `dist/main/index.js imports "${name}", which is neither bundled nor kept`,
      );
    }
  });

  it('refuses a workspace module from src, which would load beside its dist copy', async () => {
    const desktop = join(root, 'packages', 'desktop');
    write(join(desktop, 'src', 'shared.ts'), "export const shared: string = 'shared';\n");
    write(
      join(desktop, 'dist', 'main', 'index.js'),
      "export { shared } from '../shared.js';\nexport { shared as copy } from '../../src/shared.ts';\n",
    );
    await expect(stageApp({ repoRoot: root, stageDir: stage })).rejects.toThrow(
      'bundles @mlx-node/desktop/src/shared.ts, not its dist',
    );
  });

  it.each([
    ['a static import', "import color from 'supports-color';\nexport default color;\n"],
    ['import()', "export const color = () => import('supports-color');\n"],
  ])('refuses an unshipped optional peer reached through %s', async (_, source) => {
    seedPkg(root, 'supports-color');
    write(join(root, 'packages', 'desktop', 'dist', 'main', 'index.js'), source);
    await expect(stageApp({ repoRoot: root, stageDir: stage })).rejects.toThrow(
      'dist/main/index.js imports "supports-color", which is neither bundled nor kept',
    );
  });

  it('names every entry that was never built', async () => {
    rmSync(join(root, 'packages', 'cli', 'dist', 'cli.js'));
    await expect(stageApp({ repoRoot: root, stageDir: stage })).rejects.toThrow(
      `App entries not built (run: yarn build:ts):\n  ${join(root, 'packages', 'cli', 'dist', 'cli.js')}`,
    );
  });
});

describe('assertAppFileBudget', () => {
  it('accepts a bundled app and refuses the loose tree it replaced', () => {
    expect(() => assertAppFileBudget(APP_MAX_FILES)).not.toThrow();
    expect(() => assertAppFileBudget(APP_MAX_FILES + 1)).toThrow(`more than the ${APP_MAX_FILES} allowed`);
    // The loose node_modules tree of 0.0.30 held 4,109 files.
    expect(() => assertAppFileBudget(4109)).toThrow('loose tree');
  });
});

describe('runtime build assets', () => {
  function seedBuildDir(desktop: string): void {
    for (const name of [...ALL_BUILD_FILES, 'icon.icns', 'make-icons.ts', 'tray-icon-source.png']) {
      write(join(desktop, 'build', name), name);
    }
    write(join(desktop, 'build', 'icon.iconset', 'icon_16x16.png'), 'generated');
    write(join(desktop, 'build', 'msix', 'StoreLogo.png'), 'generated');
  }

  it.each([
    [undefined, RUNTIME_BUILD_FILES],
    ['darwin', RUNTIME_BUILD_FILES],
    ['win32', WINDOWS_RUNTIME_BUILD_FILES],
    ['linux', LINUX_RUNTIME_BUILD_FILES],
  ] as const)('stages only the %s runtime icons, never generator inputs', (platform, files) => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-desktop-build-'));
    const desktop = join(root, 'desktop');
    const stage = join(root, 'stage');
    try {
      seedBuildDir(desktop);
      stageRuntimeBuildFiles(desktop, stage, platform);
      expect(readdirSync(join(stage, 'build')).sort()).toEqual([...files].sort());
      expect(runtimeBuildFiles(platform)).toEqual(files);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

it('rejects a changed generated core loader instead of silently shipping a broken override', () => {
  expect(() => scopeCoreNativeOverride('module.exports = require("./native.node")')).toThrow(
    'Unrecognized core native binding override',
  );
});

it('refuses a workspace package without a files list, or with an entry it cannot copy as one name', () => {
  expect(() => workspaceShipEntries('@mlx-node/x', {})).toThrow('has no "files" list');
  for (const entry of ['dist/*.js', 'lib/index.js', '!dist', '..', '']) {
    expect(() => workspaceShipEntries('@mlx-node/x', { files: ['dist', entry] }), entry).toThrow('unstageable');
  }
  expect(workspaceShipEntries('@mlx-node/x', { files: ['dist', 'src', 'NOTICE'] })).toEqual(['dist', 'NOTICE']);
});

describe('runtimeClosure', () => {
  it('resolves workspace packages under packages/ and externals under node_modules', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-closure-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      expect(closure.workspace).toEqual(['@mlx-node/dashboard', '@mlx-node/lm', '@mlx-node/server']);
      expect(closure.external).toContain('tokenizers');
      expect(closure.external).toContain('other');
      expect(closure.external).toContain('electron-updater');
      expect(closure.external).toContain('agent-sdk');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('never queues a devDependency', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-closure-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      // `app-builder-lib` is installed and resolvable; only its declaration
      // kind keeps it out.
      expect(closure.external).not.toContain('app-builder-lib');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('reports a missing optional as skippedOptional rather than failing', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-closure-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      expect(closure.skippedOptional).toEqual(['platform-only-optional']);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('throws on a missing hard dependency — absence is never silent', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-closure-'));
    try {
      seedWorkspace(root, 'dashboard', '@mlx-node/dashboard', { dependencies: { gone: '1.0.0' } });
      expect(() => runtimeClosure(root, ['@mlx-node/dashboard'])).toThrow('Cannot resolve "gone"');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('never stages the napi prebuilt that would duplicate the native payload', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-closure-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      // The assertion is on `external` — the list that is actually COPIED — and
      // on the report beside it. One without the other is a rule that either
      // does nothing or hides what it did.
      expect(closure.external.filter((name) => name.startsWith('@mlx-node/core-'))).toEqual([]);
      expect(closure.excludedPrebuilt).toEqual(['@mlx-node/core-darwin-arm64']);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('keeps the complete CLI runtime, including provider SDKs a CLI dep may reach', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-closure-'));
    try {
      const roots = seedDashboardGraph(root);
      // `@mlx-node/cli` in the roots switches the provider-SDK exclusion off.
      // `openai` is both an agent-sdk dep and on the exclusion list, so it pins
      // the roots.includes('@mlx-node/cli') gate rather than the name set.
      seedWorkspace(root, 'cli', '@mlx-node/cli', { dependencies: { openai: '1.0.0' } });
      const cli = runtimeClosure(root, [...roots, '@mlx-node/cli']);
      expect(cli.workspace).toContain('@mlx-node/cli');
      expect(cli.external).toContain('openai');
      expect(cli.external).toContain('zod');
      expect(cli.excludedProviderSdk).toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

/**
 * The cloud-LLM SDKs.
 *
 * An agent-side dependency declares five provider SDKs as hard dependencies
 * and puts every one behind a lazy shim, so the module is fetched by the code
 * path that needs it and at no other time. This app never runs that path, so
 * the SDKs are dead weight — ~72 MB of it, 38% of the `node_modules` that
 * would otherwise ship.
 *
 * The rule names five packages and drops each one's whole subtree, because the
 * packages behind them stop being reachable. Both halves are asserted on the
 * fixture: naming without dropping would mean the walk kept a path in through
 * something else, and dropping without naming would mean the exclusion came
 * from somewhere this rule cannot defend.
 */
describe('cloud provider SDK exclusion', () => {
  it('stages none of the five provider SDKs', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-sdk-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      // On `external` — the list that is actually COPIED. A rule that reports
      // an exclusion it does not perform would satisfy an assertion on
      // `excludedProviderSdk` alone.
      expect(closure.external.filter((name) => SDK_ROOTS.includes(name))).toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('drops the subtree behind them, not just the five names', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-sdk-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      // `zod` is installed and declared only by `openai`. It leaves because
      // nothing reachable still depends on it — the same way the real tree
      // sheds protobufjs, google-auth-library, and the rest of the SDK
      // support casts. If the walk stopped deciding and only the named five
      // were filtered, this package would still ship.
      expect(closure.external).not.toContain('zod');
      expect(closure.external.filter((name) => name.startsWith('@smithy/'))).toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('reports the exclusion instead of dropping it silently', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-sdk-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      expect(closure.excludedProviderSdk.sort()).toEqual([...SDK_ROOTS].sort());
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('still reaches the SDK consumer — the SDKs are excluded, the library that lazy-loads them is not', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-sdk-'));
    try {
      const roots = seedDashboardGraph(root);
      const closure = runtimeClosure(root, roots);
      expect(closure.external).toContain('agent-sdk');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

/**
 * The exclusion list decides by NAME; the staging copy runs by DIRECTORY.
 *
 * Wherever Yarn could not hoist, those two disagree, and the disagreement is
 * silent in exactly the direction that matters: `runtimeClosure` reports the
 * package as excluded and a copy ships anyway. An SDK once nested
 * `@smithy/node-http-handler` this way; today it does not, so the rule is
 * insurance against the next version bump that re-nests an SDK.
 *
 * The interesting inputs — an excluded package nested two levels down, a
 * legitimate one beside it — have to be constructed, so this runs on a fixture
 * like everything else here.
 */
describe('pruneExcludedNested', () => {
  it('removes excluded packages from nested node_modules and leaves the rest', () => {
    const root = mkdtempSync(join(tmpdir(), 'stage-nested-'));
    try {
      const seed = (rel: string): void => {
        mkdirSync(join(root, rel), { recursive: true });
        writeFileSync(join(root, rel, 'package.json'), '{}');
      };
      // Scoped and unscoped, one and two levels deep, plus the survivors.
      seed('agent-sdk/node_modules/@smithy/node-http-handler');
      seed('agent-sdk/node_modules/typebox');
      seed('agent-cli/node_modules/openai');
      seed('agent-cli/node_modules/undici');
      seed('drizzle-orm/node_modules/@mlx-node/core-darwin-arm64');
      seed('a/node_modules/b/node_modules/@anthropic-ai/sdk');
      seed('a/node_modules/b/node_modules/chalk');

      const removed = pruneExcludedNested(root);

      expect(removed).toEqual([
        '@anthropic-ai/sdk',
        '@mlx-node/core-darwin-arm64',
        '@smithy/node-http-handler',
        'openai',
      ]);
      for (const gone of [
        'agent-sdk/node_modules/@smithy/node-http-handler',
        'agent-cli/node_modules/openai',
        'drizzle-orm/node_modules/@mlx-node/core-darwin-arm64',
        'a/node_modules/b/node_modules/@anthropic-ai/sdk',
      ]) {
        expect(existsSync(join(root, gone)), gone).toBe(false);
      }
      for (const kept of [
        'agent-sdk/node_modules/typebox',
        'agent-cli/node_modules/undici',
        'a/node_modules/b/node_modules/chalk',
      ]) {
        expect(existsSync(join(root, kept)), kept).toBe(true);
      }
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

/**
 * Files no Node runtime opens — 75 MB of the staged tree before this rule.
 *
 * The boundaries are the whole rule. `.ts` must survive (Node executes it;
 * `.d.ts` has no runtime form), and `.map` must only match behind a code
 * extension (`foo.js.map` cannot be anything but a source map; a bare `foo.map`
 * could be a package's own data).
 */
describe('isNonRuntimeFile', () => {
  it('removes declarations, source maps and build state', () => {
    for (const name of [
      'index.d.ts',
      'index.d.cts',
      'index.d.mts',
      'index.js.map',
      'index.cjs.map',
      'index.mjs.map',
      'index.d.ts.map',
      'style.css.map',
      'tsconfig.tsbuildinfo',
    ]) {
      expect(isNonRuntimeFile(name), name).toBe(true);
    }
  });

  it('keeps everything a runtime can load', () => {
    for (const name of [
      'index.js',
      'index.cjs',
      'index.mjs',
      // Node 22+ runs these directly, and packages do resolve entry points into
      // `src/*.ts`. Widening the rule to plain `.ts` breaks those silently.
      'index.ts',
      'index.cts',
      'index.mts',
      // Binary assets a package can resolve by name at runtime.
      'photon_rs_bg.wasm',
      'package.json',
      'dark.json',
      'template.html',
      'LICENSE',
      // Not a source map. Nothing in the tree ships one today, and the rule
      // must not start deleting one the day something does.
      'terrain.map',
    ]) {
      expect(isNonRuntimeFile(name), name).toBe(false);
    }
  });
});
