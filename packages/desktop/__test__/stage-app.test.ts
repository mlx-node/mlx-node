/**
 * What the bundle is allowed to contain.
 *
 * `runtimeClosure` decides, package by package, what gets copied into the
 * shipped app. Its exclusions are not size tuning — they are the difference
 * between a bundle that notarizes and one that does not, or between an app
 * that is mostly itself and one that is mostly other people's cloud SDKs. Both
 * were found by running the release gate or measuring the artifact rather than
 * by reading code:
 *
 *  - `@mlx-node/core-*` is napi's published prebuilt. Staging it shipped the
 *    239 MB native payload a second time (993 MB total) even though nothing
 *    loads it.
 *  - The cloud-LLM provider SDKs a dependency once dragged in were 114 MB of
 *    an app that exists to run models locally, reachable only from a code path
 *    this app never runs.
 *
 * The exclusions are silent by nature: the app still builds, still launches,
 * and still passes its own tests with any one wrong. Only a gate, a notary, or
 * `du` says otherwise, and all of those are minutes-to-hours away from the
 * edit. So the rules are pinned here, at the point where they are cheap to
 * check.
 *
 * These tests drive the real entry points — `runtimeClosure`, `stageApp`, and
 * `pruneExcludedNested` — over CONSTRUCTED fixture workspaces and assert on
 * the staged output: which packages land in `stage/node_modules` and which do
 * not. Nothing below reads the installed repo tree's layout; an assertion that
 * did would pin whatever dependency graph upstream happened to ship today and
 * break on every reshuffle. The exclusion lists themselves are the contract.
 */

import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { loadManifest, readBundleFile, readChatSkill } from '../../dashboard/src/chat/skills/manifest.js';
import {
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

/** A registry package under `<root>/node_modules/<name>`, manifest and entry point included. */
function seedPkg(root: string, name: string, deps: SeedDeps = {}): void {
  const dir = join(root, 'node_modules', name);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name, version: '1.0.0', ...deps }));
  writeFileSync(join(dir, 'index.js'), 'module.exports = {};');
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

/** A minimal Electron-app-shaped `desktopDir` for `stageApp`. */
function seedDesktop(root: string): string {
  const desktop = join(root, 'desktop');
  mkdirSync(join(desktop, 'dist'), { recursive: true });
  mkdirSync(join(desktop, 'build'), { recursive: true });
  writeFileSync(join(desktop, 'dist', 'index.js'), 'export {};');
  for (const name of ['iconTemplate.png', 'iconTemplate@2x.png']) writeFileSync(join(desktop, 'build', name), name);
  writeFileSync(join(desktop, 'package.json'), JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.1' }));
  return desktop;
}

describe('runtime build assets', () => {
  function seedBuildDir(desktop: string): void {
    mkdirSync(join(desktop, 'build'), { recursive: true });
    for (const name of [
      'iconTemplate.png',
      'iconTemplate@2x.png',
      'icon.icns',
      'icon.ico',
      'icon.png',
      'tray.png',
      'tray@2x.png',
      'make-icons.ts',
      'tray-icon-source.png',
    ]) {
      writeFileSync(join(desktop, 'build', name), name);
    }
    mkdirSync(join(desktop, 'build', 'icon.iconset'), { recursive: true });
    writeFileSync(join(desktop, 'build', 'icon.iconset', 'icon_16x16.png'), 'generated');
    mkdirSync(join(desktop, 'build', 'msix'), { recursive: true });
    writeFileSync(join(desktop, 'build', 'msix', 'StoreLogo.png'), 'generated');
  }

  it('stages the tray images without generator inputs by default (macOS)', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-desktop-build-'));
    const desktop = join(root, 'desktop');
    const stage = join(root, 'stage');
    try {
      seedBuildDir(desktop);

      stageRuntimeBuildFiles(desktop, stage);

      expect(readdirSync(join(stage, 'build')).sort()).toEqual([...RUNTIME_BUILD_FILES].sort());
      expect(runtimeBuildFiles()).toEqual(RUNTIME_BUILD_FILES);
      expect(runtimeBuildFiles('darwin')).toEqual(RUNTIME_BUILD_FILES);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('stages icon.ico alongside tray images on win32 without build-only inputs', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-desktop-build-win-'));
    const desktop = join(root, 'desktop');
    const stage = join(root, 'stage');
    try {
      seedBuildDir(desktop);

      stageRuntimeBuildFiles(desktop, stage, 'win32');

      expect(readdirSync(join(stage, 'build')).sort()).toEqual([...WINDOWS_RUNTIME_BUILD_FILES].sort());
      expect(runtimeBuildFiles('win32')).toEqual(WINDOWS_RUNTIME_BUILD_FILES);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('stages the colored Linux tray and window icons without the macOS template or build-only inputs', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-desktop-build-linux-'));
    const desktop = join(root, 'desktop');
    const stage = join(root, 'stage');
    try {
      seedBuildDir(desktop);

      stageRuntimeBuildFiles(desktop, stage, 'linux');

      expect(readdirSync(join(stage, 'build')).sort()).toEqual(['icon.png', 'tray.png', 'tray@2x.png']);
      expect(runtimeBuildFiles('linux')).toEqual(LINUX_RUNTIME_BUILD_FILES);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('forwards platform from stageApp so win32 stages icon.ico while default/darwin stays unchanged', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-desktop-stage-platform-'));
    try {
      const desktop = seedDesktop(root);
      seedBuildDir(desktop);
      seedPkg(root, 'fixture');

      const defaultStage = join(root, 'stage-default');
      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: defaultStage, roots: ['fixture'] });
      expect(readdirSync(join(defaultStage, 'build')).sort()).toEqual(
        ['iconTemplate.png', 'iconTemplate@2x.png'].sort(),
      );

      const darwinStage = join(root, 'stage-darwin');
      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: darwinStage, roots: ['fixture'], platform: 'darwin' });
      expect(readdirSync(join(darwinStage, 'build')).sort()).toEqual(
        ['iconTemplate.png', 'iconTemplate@2x.png'].sort(),
      );

      const winStage = join(root, 'stage-win32');
      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: winStage, roots: ['fixture'], platform: 'win32' });
      expect(readdirSync(join(winStage, 'build')).sort()).toEqual(
        ['icon.ico', 'iconTemplate.png', 'iconTemplate@2x.png'].sort(),
      );
      expect(readFileSync(join(winStage, 'build', 'icon.ico'), 'utf8')).toBe('icon.ico');

      const linuxStage = join(root, 'stage-linux');
      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: linuxStage, roots: ['fixture'], platform: 'linux' });
      expect(readdirSync(join(linuxStage, 'build')).sort()).toEqual(['icon.png', 'tray.png', 'tray@2x.png']);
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

describe('packaged update eligibility', () => {
  it.each([undefined, false, true])('enables updates only when the packager explicitly signs: %s', (autoUpdates) => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-update-stage-'));
    const desktop = join(root, 'desktop');
    const stage = join(root, 'stage');
    try {
      mkdirSync(join(desktop, 'dist'), { recursive: true });
      mkdirSync(join(desktop, 'build'), { recursive: true });
      writeFileSync(join(desktop, 'dist', 'index.js'), 'export {};');
      for (const name of ['iconTemplate.png', 'iconTemplate@2x.png']) {
        writeFileSync(join(desktop, 'build', name), name);
      }
      // The source manifest must not be able to opt an unsigned package in.
      writeFileSync(join(desktop, 'package.json'), JSON.stringify({ version: '0.0.13', autoUpdates: true }));
      mkdirSync(join(root, 'node_modules', 'fixture'), { recursive: true });
      writeFileSync(join(root, 'node_modules', 'fixture', 'package.json'), JSON.stringify({ name: 'fixture' }));
      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: stage, roots: ['fixture'], autoUpdates });
      const manifest = JSON.parse(readFileSync(join(stage, 'package.json'), 'utf-8')) as { autoUpdates: boolean };
      expect(manifest.autoUpdates).toBe(autoUpdates === true);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe('staged display name', () => {
  it('names the packaged app APP_NAME whatever the source manifest says', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-name-stage-'));
    const stage = join(root, 'stage');
    try {
      const desktop = seedDesktop(root);
      writeFileSync(join(desktop, 'package.json'), JSON.stringify({ version: '0.0.1', productName: 'mlx-node' }));
      seedPkg(root, 'fixture');
      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: stage, roots: ['fixture'] });
      const manifest = JSON.parse(readFileSync(join(stage, 'package.json'), 'utf-8')) as { productName: string };
      expect(manifest.productName).toBe(APP_NAME);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

it('stages a fat addon package verbatim, foreign .node slices included', () => {
  const root = mkdtempSync(join(tmpdir(), 'mlx-fat-addon-stage-'));
  const desktop = join(root, 'desktop');
  const stage = join(root, 'stage');
  const dashboard = join(root, 'packages', 'dashboard');
  try {
    mkdirSync(join(desktop, 'dist'), { recursive: true });
    mkdirSync(join(desktop, 'build'), { recursive: true });
    for (const name of ['iconTemplate.png', 'iconTemplate@2x.png']) writeFileSync(join(desktop, 'build', name), name);
    mkdirSync(join(dashboard, 'dist'), { recursive: true });
    writeFileSync(
      join(dashboard, 'package.json'),
      JSON.stringify({
        name: '@mlx-node/dashboard',
        files: ['dist'],
        dependencies: { 'fat-addon': '0.23.2', other: '1.0.0' },
      }),
    );
    for (const name of ['fat-addon', 'other']) {
      const dir = join(root, 'node_modules', name);
      mkdirSync(dir, { recursive: true });
      writeFileSync(join(dir, 'package.json'), JSON.stringify({ name }));
      writeFileSync(join(dir, 'index.js'), 'module.exports = {};');
      for (const file of [
        'fat-addon.darwin-arm64.node',
        'fat-addon.darwin-universal.node',
        'fat-addon.linux-x64-gnu.node',
      ])
        writeFileSync(join(dir, file), file);
    }
    stageApp({ repoRoot: root, desktopDir: desktop, stageDir: stage, roots: ['@mlx-node/dashboard'] });
    const modules = join(stage, 'node_modules');
    // No per-package copy filter anymore: whatever an external ships, ships.
    for (const name of ['fat-addon', 'other']) {
      expect(readdirSync(join(modules, name)).filter((n) => n.endsWith('.node'))).toHaveLength(3);
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

/**
 * A workspace package ships what its `files` list declares, minus `src`. The dashboard's `skills` bundle is the
 * case this guards: a staging copy that knew only `dist` and `web` shipped an app whose Chat was blocked as
 * `skill-bundle-corrupt` on every install. The last test reads the real dashboard manifest and skills on purpose:
 * that pair is the contract, and the dashboard's own bundle check must accept the staged copy.
 */
describe('workspace package contents', () => {
  it('ships every files entry except src, and nothing the list leaves out', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-ws-files-'));
    try {
      const desktop = seedDesktop(root);
      const stage = join(root, 'stage');
      const pkgDir = join(root, 'packages', 'rerank');
      seedWorkspace(root, 'rerank', '@mlx-node/rerank', {});
      writeFileSync(
        join(pkgDir, 'package.json'),
        JSON.stringify({ name: '@mlx-node/rerank', files: ['dist', 'assets', 'src', 'NOTICE'] }),
      );
      mkdirSync(join(pkgDir, 'assets'), { recursive: true });
      writeFileSync(join(pkgDir, 'assets', 'table.json'), '{}');
      mkdirSync(join(pkgDir, 'src'), { recursive: true });
      writeFileSync(join(pkgDir, 'src', 'index.ts'), 'export {};');
      writeFileSync(join(pkgDir, 'NOTICE'), 'notice');
      writeFileSync(join(pkgDir, 'README.md'), 'readme');
      mkdirSync(join(pkgDir, 'node_modules', 'electron'), { recursive: true });

      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: stage, roots: ['@mlx-node/rerank'] });

      const staged = join(stage, 'node_modules', '@mlx-node', 'rerank');
      expect(readdirSync(staged).sort()).toEqual(['NOTICE', 'assets', 'dist', 'package.json']);
      expect(readFileSync(join(staged, 'assets', 'table.json'), 'utf8')).toBe('{}');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('refuses a package without a files list, or with an entry it cannot copy as one name', () => {
    expect(() => workspaceShipEntries('@mlx-node/x', {})).toThrow('has no "files" list');
    for (const entry of ['dist/*.js', 'lib/index.js', '!dist', '..', '']) {
      expect(() => workspaceShipEntries('@mlx-node/x', { files: ['dist', entry] }), entry).toThrow('unstageable');
    }
  });

  it('stages the dashboard skills bundle so that the dashboard bundle check accepts it', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-ws-skills-'));
    try {
      const desktop = seedDesktop(root);
      const stage = join(root, 'stage');
      const realDashboard = join(import.meta.dirname, '..', '..', 'dashboard');
      const real = JSON.parse(readFileSync(join(realDashboard, 'package.json'), 'utf8')) as { files: string[] };
      const pkgDir = join(root, 'packages', 'dashboard');
      seedWorkspace(root, 'dashboard', '@mlx-node/dashboard', {});
      writeFileSync(join(pkgDir, 'package.json'), JSON.stringify({ name: '@mlx-node/dashboard', files: real.files }));
      cpSync(join(realDashboard, 'skills'), join(pkgDir, 'skills'), { recursive: true });

      stageApp({ repoRoot: root, desktopDir: desktop, stageDir: stage, roots: ['@mlx-node/dashboard'] });

      const skills = join(stage, 'node_modules', '@mlx-node', 'dashboard', 'skills');
      expect(readChatSkill(skills).length).toBeGreaterThan(0);
      const manifest = loadManifest(skills);
      expect(Object.keys(manifest.bundles).length).toBeGreaterThan(0);
      for (const [id, bundle] of Object.entries(manifest.bundles)) {
        for (const file of bundle.files) {
          expect(readBundleFile(skills, bundle, file).length, `${id}/${file.path}`).toBe(file.bytes);
        }
      }
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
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

  it('stages a complete app: closure, exclusion and nested pruning all land in stage/node_modules', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-e2e-stage-'));
    try {
      const roots = seedDashboardGraph(root);
      const desktop = seedDesktop(root);
      const stage = join(root, 'stage');
      // `keep` asks for two provider SDKs, one of which Yarn nested instead of
      // hoisting, a normal nested package that must survive the same walk, and
      // a platform-gated napi optional.
      seedPkg(root, 'keep', {
        dependencies: { openai: '1.0.0', '@smithy/node-http-handler': '1.0.0', chalk: '1.0.0' },
        optionalDependencies: { '@mlx-node/core-darwin-arm64': '1.0.0' },
      });
      seedPkg(root, 'chalk');
      const nested = join(root, 'node_modules', 'keep', 'node_modules');
      mkdirSync(join(nested, '@smithy', 'node-http-handler'), { recursive: true });
      writeFileSync(
        join(nested, '@smithy', 'node-http-handler', 'package.json'),
        JSON.stringify({ name: '@smithy/node-http-handler', version: '9.9.9' }),
      );
      mkdirSync(join(nested, 'chalk'), { recursive: true });
      writeFileSync(join(nested, 'chalk', 'package.json'), JSON.stringify({ name: 'chalk', version: '9.9.9' }));
      writeFileSync(join(nested, 'chalk', 'index.js'), 'module.exports = {};');

      const staged = stageApp({ repoRoot: root, desktopDir: desktop, stageDir: stage, roots: [...roots, 'keep'] });
      const modules = join(stage, 'node_modules');

      // What ships: `keep`, its hoisted `chalk`, and the rest of the dashboard
      // graph. What does not: every name on an exclusion list, top-level AND
      // nested.
      expect(existsSync(join(modules, 'keep'))).toBe(true);
      expect(existsSync(join(modules, 'chalk'))).toBe(true);
      expect(existsSync(join(modules, 'agent-sdk'))).toBe(true);
      expect(existsSync(join(modules, 'openai'))).toBe(false);
      expect(existsSync(join(modules, '@smithy'))).toBe(false);
      expect(existsSync(join(modules, '@mlx-node', 'core-darwin-arm64'))).toBe(false);
      expect(existsSync(join(modules, 'keep', 'node_modules', '@smithy', 'node-http-handler'))).toBe(false);
      expect(existsSync(join(modules, 'keep', 'node_modules', 'chalk'))).toBe(true);

      // And each outcome is reported, not silent. `keep` and `agent-sdk`
      // between them reach all five SDK names.
      expect(staged.excludedProviderSdk.sort()).toEqual([...SDK_ROOTS].sort());
      expect(staged.excludedPrebuilt).toEqual(['@mlx-node/core-darwin-arm64']);
      expect(staged.prunedNested).toEqual(['@smithy/node-http-handler']);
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

/**
 * `isNonRuntimeFile` pins the boundary; this pins the sweep that uses it.
 *
 * `pruneNonRuntime` walks the staged node_modules — nested copies included —
 * and then the app's own `dist`, deleting by filename and by directory name.
 * If that step were deleted outright every other test here stays green: the
 * staging assertions name packages, not what a package happens to ship inside
 * itself. So the fixture plants what the rule exists to remove — declaration
 * files, source maps, tsbuildinfo, a `docs/` and a nested `examples/` — and
 * the assertion lands on both halves of the contract: the staged tree lacks
 * them, and `prunedDirs`/`prunedFiles` say so.
 */
describe('non-runtime pruning', () => {
  it('removes declarations, maps, build state and doc dirs — staged tree and report agree', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-prune-stage-'));
    try {
      const roots = seedDashboardGraph(root);
      const desktop = seedDesktop(root);
      const stage = join(root, 'stage');
      const other = join(root, 'node_modules', 'other');

      // File-level pruning inside a staged package — one specimen per pattern.
      for (const name of ['index.d.ts', 'index.js.map', 'tsconfig.tsbuildinfo']) {
        writeFileSync(join(other, name), name);
      }
      // A plain `.ts` beside them: the rule must not touch what Node can run.
      writeFileSync(join(other, 'tool.ts'), 'export {};');
      // Dir-level pruning at the package root…
      mkdirSync(join(other, 'docs'), { recursive: true });
      writeFileSync(join(other, 'docs', 'guide.md'), 'readme');
      // …and inside a nested node_modules, which the walk must recurse into.
      const inner = join(other, 'node_modules', 'inner');
      mkdirSync(join(inner, 'examples'), { recursive: true });
      writeFileSync(join(inner, 'package.json'), JSON.stringify({ name: 'inner' }));
      writeFileSync(join(inner, 'index.js'), 'module.exports = {};');
      writeFileSync(join(inner, 'index.d.ts'), 'declare const x: number;');
      writeFileSync(join(inner, 'examples', 'demo.js'), 'module.exports = {};');
      // The app's own dist is swept too: `tsc -b` emits these beside every entry.
      writeFileSync(join(desktop, 'dist', 'index.d.ts'), 'export {};');
      writeFileSync(join(desktop, 'dist', 'index.js.map'), '{}');

      const staged = stageApp({ repoRoot: root, desktopDir: desktop, stageDir: stage, roots });
      const modules = join(stage, 'node_modules');
      const stagedOther = join(modules, 'other');
      const stagedInner = join(stagedOther, 'node_modules', 'inner');

      // Gone from the staged tree — files, whole dirs, and the app's own dist.
      for (const gone of [
        join(stagedOther, 'index.d.ts'),
        join(stagedOther, 'index.js.map'),
        join(stagedOther, 'tsconfig.tsbuildinfo'),
        join(stagedOther, 'docs'),
        join(stagedInner, 'index.d.ts'),
        join(stagedInner, 'examples'),
        join(stage, 'dist', 'index.d.ts'),
        join(stage, 'dist', 'index.js.map'),
      ]) {
        expect(existsSync(gone), gone).toBe(false);
      }
      // Kept: everything a runtime can load, including the nested package and
      // the `.ts` file the file rule deliberately does not match.
      for (const kept of [
        join(stagedOther, 'index.js'),
        join(stagedOther, 'tool.ts'),
        join(stagedInner, 'index.js'),
        join(stagedInner, 'package.json'),
        join(stage, 'dist', 'index.js'),
      ]) {
        expect(existsSync(kept), kept).toBe(true);
      }

      // Reported, not silent: three files + two dirs under `other`, two files
      // under the app's dist. An exact count pins both directions — a sweep
      // that deleted nothing reports 0, and one that over-deleted would have
      // tripped the `kept` assertions above.
      expect(staged.prunedDirs).toBe(2);
      expect(staged.prunedFiles).toBe(6);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
