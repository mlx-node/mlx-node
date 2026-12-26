/**
 * Build the app directory `@electron/packager` copies (`Contents/Resources/app`, `resources/app`).
 *
 * The app's JS ships as one bundle: every entry in APP_ENTRIES is built from the workspace packages' `dist` into
 * `app/dist` with shared chunks in `app/dist/chunks`. Only the packages in APP_KEPT_PACKAGES stay files, under
 * `app/node_modules`. The loose `node_modules` tree this replaced held about 4,100 files, and the Windows installer
 * writes and deletes each one separately.
 *
 * Inputs are the built `dist` trees and the installed `node_modules`, so the result needs no network and ships
 * exactly the versions that were tested.
 */

import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { isBuiltin } from 'node:module';
import { join, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';

import { build } from 'vite-plus/pack';

import { APP_NAME } from '../src/app-name.js';
import {
  APP_ASSET_DIRS,
  APP_ENTRIES,
  APP_FRAME_PRELOAD,
  APP_KEPT_PACKAGES,
  APP_MAIN,
  APP_MAX_FILES,
  APP_PINNED_MODULES,
  APP_PRELOAD,
  GENUI_ADDON_FILES,
  type WorkspaceFile,
} from './app-layout.js';

export const RUNTIME_BUILD_FILES = ['iconTemplate.png', 'iconTemplate@2x.png'] as const;
export const WINDOWS_RUNTIME_BUILD_FILES = ['icon.ico', 'iconTemplate.png', 'iconTemplate@2x.png'] as const;
export const LINUX_RUNTIME_BUILD_FILES = ['icon.png', 'tray.png', 'tray@2x.png'] as const;

export function runtimeBuildFiles(platform: NodeJS.Platform = 'darwin'): readonly string[] {
  if (platform === 'win32') return WINDOWS_RUNTIME_BUILD_FILES;
  if (platform === 'linux') return LINUX_RUNTIME_BUILD_FILES;
  return RUNTIME_BUILD_FILES;
}

/** The `@mlx-node/genui` addon file the app of `platform` ships. */
export function genuiAddonFile(platform: NodeJS.Platform = 'darwin'): string {
  if (platform === 'win32') return GENUI_ADDON_FILES.win32;
  if (platform === 'linux') return GENUI_ADDON_FILES.linux;
  return GENUI_ADDON_FILES.darwin;
}

/**
 * Only the runtime icon files are opened by the running app (`iconTemplate*.png`
 * for the macOS menu bar, `icon.ico` on Windows for the tray and window icon,
 * and on Linux `tray*.png` for the tray plus `icon.png` for the window, which
 * Electron Packager does not set there). `icon.icns` is installed by Electron
 * Packager on macOS, while the generator, its ignored iconset, and the Store
 * `msix/` tiles are build inputs that do not belong in the staged app directory.
 */
export function stageRuntimeBuildFiles(
  desktopDir: string,
  stageDir: string,
  platform: NodeJS.Platform = 'darwin',
): void {
  const target = join(stageDir, 'build');
  mkdirSync(target, { recursive: true });
  for (const name of runtimeBuildFiles(platform)) {
    cpSync(join(desktopDir, 'build', name), join(target, name));
  }
}

interface PackageJson {
  name?: string;
  version?: string;
  files?: string[];
  dependencies?: Record<string, string>;
  optionalDependencies?: Record<string, string>;
}

/**
 * `src` is listed for the `@mlx-node/source` export condition, which only dev and test runs set; the packaged app
 * resolves every workspace export to `dist`.
 */
const SOURCE_ONLY_ENTRIES = new Set(['src']);

/**
 * What a staged workspace package ships beside its `package.json`: its own `files` list, minus source-only entries.
 * A package without one, or with an entry that is not a plain top-level name, is refused rather than guessed at.
 */
export function workspaceShipEntries(name: string, pkg: PackageJson): string[] {
  if (!Array.isArray(pkg.files)) throw new Error(`Workspace package "${name}" has no "files" list to stage from`);
  const entries: string[] = [];
  for (const entry of pkg.files) {
    const plainName =
      typeof entry === 'string' &&
      entry !== '' &&
      entry !== '.' &&
      entry !== '..' &&
      !['/', '\\', '*', '!'].some((c) => entry.includes(c));
    if (!plainName) {
      throw new Error(`Workspace package "${name}" has an unstageable "files" entry: ${JSON.stringify(entry)}`);
    }
    if (!SOURCE_ONLY_ENTRIES.has(entry)) entries.push(entry);
  }
  return entries;
}

function readJson(path: string): PackageJson | null {
  try {
    return JSON.parse(readFileSync(path, 'utf-8')) as PackageJson;
  } catch {
    return null;
  }
}

/** Workspace packages resolve to `packages/<dir>`, everything else to the root tree. */
function workspaceDirFor(repoRoot: string, name: string): string | null {
  if (!name.startsWith('@mlx-node/')) return null;
  const dir = join(repoRoot, 'packages', name.slice('@mlx-node/'.length));
  return existsSync(join(dir, 'package.json')) ? dir : null;
}

function workspacePath(repoRoot: string, source: WorkspaceFile): string {
  const dir = workspaceDirFor(repoRoot, source.package);
  if (dir === null) throw new Error(`Cannot find workspace package "${source.package}" under ${repoRoot}/packages`);
  return join(dir, source.file);
}

/**
 * napi-rs publishes one prebuilt package per platform (`@mlx-node/core-darwin-arm64`,
 * `-linux-x64-gnu`, …) and declares them as optionalDependencies of `@mlx-node/core`.
 *
 * They must NOT be staged. The darwin one alone is 239 MB — the same `.node` and
 * both metallibs the bundle already ships at `Contents/Resources/native/` — so
 * including it shipped the entire native payload TWICE and took the app from
 * ~754 MB to 993 MB. Nothing loads it either: `packages/core/index.cjs` checks
 * `NAPI_RS_NATIVE_LIBRARY_PATH` first, and packaging points that at the staged
 * copy precisely so the addon lives in exactly one place.
 */
function isPrebuiltAddonPackage(name: string): boolean {
  return name.startsWith('@mlx-node/core-');
}

/** Give only the bundled core loader an app-specific override. Other napi-rs
 * packages (notably Keyring) must still resolve their own native libraries.
 * Keep the generic fallback for existing inference-sidecar environments.
 */
export function scopeCoreNativeOverride(binding: string): string {
  const generic = 'process.env.NAPI_RS_NATIVE_LIBRARY_PATH';
  // Fail packaging if napi-rs changes the generated loader contract.
  if (binding.split(generic).length !== 3) throw new Error('Unrecognized core native binding override');
  return binding.replaceAll(generic, `(process.env.MLX_CORE_NATIVE_LIBRARY_PATH || ${generic})`);
}

/**
 * Nothing a local-inference app runs outside the CLI opens a cloud-LLM provider SDK, so no other entry may bundle
 * one, and a closure not rooted at @mlx-node/cli never copies one. A closure rooted at @mlx-node/cli keeps them in
 * case a CLI dependency legitimately reaches one. Nested package pruning uses the same rule.
 */
const CLOUD_PROVIDER_SDKS = new Set([
  '@anthropic-ai/sdk',
  '@aws-sdk/client-bedrock-runtime',
  '@google/genai',
  '@smithy/node-http-handler',
  'openai',
]);

function isExcludedPackage(name: string, includeCloudProviders = false): boolean {
  return isPrebuiltAddonPackage(name) || (!includeCloudProviders && CLOUD_PROVIDER_SDKS.has(name));
}

/**
 * Transitive runtime closure of `roots`.
 *
 * devDependencies are excluded, which is what keeps Electron itself (a
 * devDependency, ~277 MB) from shipping a second copy inside the app.
 *
 * `optionalDependencies` are followed but **may legitimately be absent**, and the
 * distinction is load-bearing rather than pedantic. napi-rs packages fan out to
 * one prebuilt per platform (`…-win32-x64-msvc`, `…-linux-x64-gnu`, and so on),
 * of which only the darwin one is installed on a Mac, so treating a missing
 * optional as fatal fails the build on a package that could never have been
 * used. A missing HARD dependency stays fatal: its symptom in a packaged app is
 * a module-not-found on a code path nobody exercised before shipping.
 */
export function runtimeClosure(
  repoRoot: string,
  roots: string[],
): {
  external: string[];
  workspace: string[];
  skippedOptional: string[];
  excludedPrebuilt: string[];
  excludedProviderSdk: string[];
} {
  const external = new Set<string>();
  const workspace = new Set<string>();
  const skippedOptional: string[] = [];
  const excludedPrebuilt: string[] = [];
  const excludedProviderSdk: string[] = [];
  const seen = new Set<string>();
  const queue: Array<{ name: string; optional: boolean }> = roots.map((name) => ({ name, optional: false }));

  while (queue.length > 0) {
    const { name, optional } = queue.pop() as { name: string; optional: boolean };
    if (seen.has(name)) continue;
    seen.add(name);

    if (isPrebuiltAddonPackage(name)) {
      excludedPrebuilt.push(name);
      continue;
    }

    if (!roots.includes('@mlx-node/cli') && CLOUD_PROVIDER_SDKS.has(name)) {
      excludedProviderSdk.push(name);
      continue;
    }

    const wsDir = workspaceDirFor(repoRoot, name);
    const pkgPath = wsDir === null ? join(repoRoot, 'node_modules', name, 'package.json') : join(wsDir, 'package.json');
    const pkg = readJson(pkgPath);
    if (pkg === null) {
      if (optional) {
        skippedOptional.push(name);
        continue;
      }
      throw new Error(`Cannot resolve "${name}" for the bundle (looked at ${pkgPath}). Run: vp install`);
    }
    if (wsDir === null) external.add(name);
    else workspace.add(name);

    for (const dep of Object.keys(pkg.dependencies ?? {})) queue.push({ name: dep, optional: false });
    for (const dep of Object.keys(pkg.optionalDependencies ?? {})) queue.push({ name: dep, optional: true });
  }
  return {
    external: [...external].sort(),
    workspace: [...workspace].sort(),
    skippedOptional: skippedOptional.sort(),
    excludedPrebuilt: excludedPrebuilt.sort(),
    excludedProviderSdk: excludedProviderSdk.sort(),
  };
}

/**
 * Directories inside a published package that are never imported at runtime.
 *
 * Pruning them is not a size optimisation that happens to help — it is required.
 * `@electron/osx-sign` walks the bundle and tries to sign anything that looks like
 * a binary, and a published package's `examples/` tree can ship real binary
 * payloads (one dependency's example dir carried a `doom.wasm` build). A .wasm
 * is not a Mach-O, codesign fails on it, and the whole signing step dies on a
 * demo binary that has no business being in an inference app in the first place.
 *
 * Deliberately conservative: only directories that are unambiguously not shipping
 * code. `src/` is NOT pruned — plenty of packages resolve their entry points into
 * it — and neither is anything that could be a runtime asset.
 */
const NON_RUNTIME_DIRS = new Set(['examples', 'example', '__tests__', '.github', 'docs']);

/**
 * Files a Node runtime never opens: TypeScript declarations, source maps, and
 * `tsc -b`'s incremental state.
 *
 * Narrow on purpose, in both directions:
 *
 *  - `.d.ts`/`.d.cts`/`.d.mts` only, never plain `.ts`. Node 22+ executes `.ts`
 *    directly, so a package whose entry point resolves into `src/*.ts` would stop
 *    working; a declaration file has no runtime form to resolve to.
 *  - `.map` matched only behind a code extension. A stray `foo.map` could be a
 *    package's own data; `foo.js.map` cannot be anything but a source map.
 *
 * Neither Electron nor this app enables source maps (no `--enable-source-maps`,
 * no `setSourceMapsEnabled`), and a `//# sourceMappingURL` pointing at a file
 * that is gone is ignored rather than fatal even when they are on.
 */
const NON_RUNTIME_FILE = /(\.d\.[cm]?ts|\.(?:[cm]?[jt]s|css)\.map|\.tsbuildinfo)$/;

/** Exported so the rule itself can be pinned, not just its effect on one tree. */
export function isNonRuntimeFile(name: string): boolean {
  return NON_RUNTIME_FILE.test(name);
}

interface PruneCount {
  dirs: number;
  files: number;
}

/** Recurses through nested `node_modules` as well: Yarn hoists most of the tree, but not all of it. */
function pruneNonRuntime(dir: string, count: PruneCount = { dirs: 0, files: 0 }): PruneCount {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      if (NON_RUNTIME_DIRS.has(entry.name)) {
        rmSync(join(dir, entry.name), { recursive: true, force: true });
        count.dirs += 1;
        continue;
      }
      pruneNonRuntime(join(dir, entry.name), count);
      continue;
    }
    if (entry.isFile() && NON_RUNTIME_FILE.test(entry.name)) {
      rmSync(join(dir, entry.name), { force: true });
      count.files += 1;
    }
  }
  return count;
}

/** Package names directly under a `node_modules` directory, `@scope/name` included. */
function packageNamesIn(nodeModules: string): string[] {
  const names: string[] = [];
  for (const entry of readdirSync(nodeModules, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    if (!entry.name.startsWith('@')) {
      names.push(entry.name);
      continue;
    }
    for (const scoped of readdirSync(join(nodeModules, entry.name), { withFileTypes: true })) {
      if (scoped.isDirectory()) names.push(`${entry.name}/${scoped.name}`);
    }
  }
  return names;
}

/**
 * Remove excluded packages that ride in on a nested `node_modules`.
 *
 * `runtimeClosure` decides by NAME while the copy happens by DIRECTORY, and the
 * two disagree wherever Yarn could not hoist: a dependency once carried its own
 * `node_modules/@smithy/node-http-handler`, which the exclusion list refused and
 * staging shipped anyway.
 */
export function pruneExcludedNested(modules: string, includeCloudProviders = false): string[] {
  const removed: string[] = [];
  const visit = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const child = join(dir, entry.name);
      if (entry.name === 'node_modules') {
        for (const name of packageNamesIn(child)) {
          if (!isExcludedPackage(name, includeCloudProviders)) continue;
          rmSync(join(child, name), { recursive: true, force: true });
          removed.push(name);
        }
      }
      visit(child);
    }
  };
  visit(modules);
  return removed.sort();
}

/** Regular files under `dir`, recursively. */
export function countFiles(dir: string): number {
  let count = 0;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) count += countFiles(join(dir, entry.name));
    else if (entry.isFile()) count += 1;
  }
  return count;
}

/** Fail when a staged app holds more files than APP_MAX_FILES: the sign of a loose `node_modules` tree coming back. */
export function assertAppFileBudget(fileCount: number, max: number = APP_MAX_FILES): void {
  if (fileCount > max) {
    throw new Error(
      `Staged app holds ${fileCount} files, more than the ${max} allowed (APP_MAX_FILES in scripts/app-layout.ts). ` +
        'Something is shipping as a loose tree instead of being bundled.',
    );
  }
}

/** Electron 45 runs Node 24. */
const ELECTRON_NODE_TARGET = 'node24';

/** Entries whose process never maps the native addon: MAIN, the Control Panel with its DB worker, the 1Password helper, the browser and iMessage MCP servers. */
const ADDON_FREE_ENTRIES = [
  'main/index',
  'control-panel/index',
  'onepassword/index',
  'worker/db-worker',
  'chat/browser/server',
  'chat/imessage/server',
];

/** The one entry that may bundle a cloud-LLM provider SDK. */
const CLI_ENTRY = 'cli';

/**
 * Bundled modules that read `import.meta` only to resolve packages from `node_modules` or to walk up to the app
 * directory, which works from any chunk. Any other module that reads `import.meta`, `__dirname` or `__filename` must
 * be pinned in APP_PINNED_MODULES or listed here, or staging fails.
 */
const POSITION_FREE_MODULES: readonly WorkspaceFile[] = [
  // createRequire resolves @mlx-node/core.
  { package: '@mlx-node/dashboard', file: 'dist/api/handlers/host.js' },
  // createRequire loads @napi-rs/canvas and pdfjs-dist.
  { package: '@mlx-node/lm', file: 'dist/clairic-pdf.js' },
  // createRequire loads @mlx-node/core.
  { package: '@mlx-node/server', file: 'dist/base64.js' },
  // Walks up to Resources/app to find Resources/native/mlx-agent.
  { package: '@mlx-node/agent', file: 'dist/binary.js' },
];

/**
 * Optional peers a bundled package probes for with `require()` inside try/catch (`debug` and `supports-color`). No
 * entry package declares one, so none ships and the probe fails as it does in any install without them, instead of
 * bundling whatever the build machine happens to have hoisted.
 */
const UNSHIPPED_OPTIONAL_PEERS = new Set(['supports-color']);

function isKeptImport(specifier: string): boolean {
  return Object.keys(APP_KEPT_PACKAGES).some((name) => specifier === name || specifier.startsWith(`${name}/`));
}

function toPosix(path: string): string {
  return path.split(sep).join('/');
}

/** The package a bundled module belongs to, and the module's path inside it. */
function moduleOwner(repoRoot: string, id: string): { name: string; rest: string[] } | null {
  const parts = toPosix(relative(repoRoot, id)).split('/');
  const nm = parts.lastIndexOf('node_modules');
  if (nm >= 0 && nm + 1 < parts.length) {
    const width = parts[nm + 1]!.startsWith('@') ? 2 : 1;
    return { name: parts.slice(nm + 1, nm + 1 + width).join('/'), rest: parts.slice(nm + 1 + width) };
  }
  if (parts[0] === 'packages' && parts.length > 2) {
    const name = readJson(join(repoRoot, 'packages', parts[1]!, 'package.json'))?.name;
    if (name !== undefined) return { name, rest: parts.slice(2) };
  }
  return null;
}

interface Chunk {
  fileName: string;
  isEntry: boolean;
  code: string;
  imports: string[];
  dynamicImports: string[];
  modules: Record<string, { code: string | null }>;
}

/**
 * Every rule the bundle must keep, one message per break. Rolldown output metadata is the input, so the rules see
 * the module graph the app will run, not the source graph.
 */
function bundleProblems(repoRoot: string, chunks: Chunk[]): string[] {
  const problems: string[] = [];
  const byFile = new Map(chunks.map((chunk) => [chunk.fileName, chunk]));
  const samePath = (a: string, b: string): boolean => resolve(a) === resolve(b);

  for (const name of Object.keys(APP_ENTRIES)) {
    if (byFile.get(`${name}.js`)?.isEntry !== true) problems.push(`entry dist/${name}.js was not emitted`);
  }

  for (const [name, source] of Object.entries(APP_PINNED_MODULES)) {
    const path = workspacePath(repoRoot, source);
    const homes = chunks.filter((chunk) => Object.keys(chunk.modules).some((id) => samePath(id, path)));
    if (homes.length !== 1 || homes[0]!.fileName !== `${name}.js`) {
      const found = homes.map((chunk) => chunk.fileName).join(', ') || 'no chunk';
      problems.push(`${source.package}/${source.file} must be alone in dist/${name}.js, found in ${found}`);
    }
  }

  const located = [...Object.values(APP_PINNED_MODULES), ...POSITION_FREE_MODULES].flatMap((source) => {
    const dir = workspaceDirFor(repoRoot, source.package);
    return dir === null ? [] : [join(dir, source.file)];
  });
  const declared = runtimeClosure(repoRoot, [...new Set(Object.values(APP_ENTRIES).map((entry) => entry.package))]);
  const declaredWorkspace = new Set(declared.workspace);
  const declaredExternal = new Set(declared.external);
  const buildPaths = [repoRoot, toPosix(repoRoot), pathToFileURL(repoRoot).href];

  for (const chunk of chunks) {
    for (const specifier of [...chunk.imports, ...chunk.dynamicImports]) {
      if (byFile.has(specifier) || isBuiltin(specifier) || specifier === 'electron' || isKeptImport(specifier))
        continue;
      problems.push(`dist/${chunk.fileName} imports "${specifier}", which is neither bundled nor kept`);
    }
    for (const [id, module] of Object.entries(chunk.modules)) {
      if (id.startsWith('\0')) continue;
      const owner = moduleOwner(repoRoot, id);
      if (owner === null) {
        problems.push(`dist/${chunk.fileName} bundles ${id}, which is outside the workspace`);
        continue;
      }
      if (declaredWorkspace.has(owner.name)) {
        // `package.json` is inlined by `import … with { type: 'json' }`.
        if (owner.rest[0] !== 'dist' && owner.rest.join('/') !== 'package.json') {
          problems.push(`dist/${chunk.fileName} bundles ${owner.name}/${owner.rest.join('/')}, not its dist`);
        }
      } else if (!declaredExternal.has(owner.name)) {
        problems.push(`dist/${chunk.fileName} bundles ${owner.name}, which no entry package declares as a dependency`);
      }
      const code = module.code ?? '';
      const readsLocation = ['import.meta', '__dirname', '__filename'].some((token) => code.includes(token));
      if (readsLocation && !located.some((path) => samePath(id, path))) {
        problems.push(
          `${owner.name}/${owner.rest.join('/')} reads its own location; pin it in APP_PINNED_MODULES or list it in POSITION_FREE_MODULES`,
        );
      }
    }
    for (const path of buildPaths) {
      if (chunk.code.includes(path)) problems.push(`dist/${chunk.fileName} embeds the build path ${path}`);
    }
  }

  const reach = (entry: string): Chunk[] => {
    const seen = new Set<string>();
    const queue = [`${entry}.js`];
    for (let file = queue.pop(); file !== undefined; file = queue.pop()) {
      if (seen.has(file)) continue;
      seen.add(file);
      const chunk = byFile.get(file);
      if (chunk !== undefined) queue.push(...chunk.imports, ...chunk.dynamicImports);
    }
    return [...seen].flatMap((file) => byFile.get(file) ?? []);
  };
  for (const entry of ADDON_FREE_ENTRIES) {
    for (const chunk of reach(entry)) {
      if ([...chunk.imports, ...chunk.dynamicImports].some((s) => s === '@mlx-node/core')) {
        problems.push(`dist/${entry}.js reaches @mlx-node/core through dist/${chunk.fileName}`);
      }
    }
  }
  for (const entry of Object.keys(APP_ENTRIES).filter((name) => name !== CLI_ENTRY)) {
    for (const chunk of reach(entry)) {
      for (const id of Object.keys(chunk.modules)) {
        const owner = id.startsWith('\0') ? null : moduleOwner(repoRoot, id);
        if (owner !== null && CLOUD_PROVIDER_SDKS.has(owner.name)) {
          problems.push(`dist/${entry}.js bundles ${owner.name} through dist/${chunk.fileName}`);
        }
      }
    }
  }
  return [...new Set(problems)];
}

/** Bundle APP_ENTRIES into `appDir/dist`, check the bundle, and return its output file count. */
async function bundleApp(repoRoot: string, appDir: string): Promise<number> {
  const pinned = Object.entries(APP_PINNED_MODULES).map(([name, source]) => ({
    name,
    path: resolve(workspacePath(repoRoot, source)),
  }));
  const pinnedNames = new Set(pinned.map((p) => p.name));
  const entries = Object.entries(APP_ENTRIES).map(([name, source]) => [name, workspacePath(repoRoot, source)] as const);
  const unbuilt = entries.filter(([, path]) => !existsSync(path)).map(([, path]) => path);
  if (unbuilt.length > 0) throw new Error(`App entries not built (run: yarn build:ts):\n  ${unbuilt.join('\n  ')}`);
  const handle = await build({
    config: false,
    // The staged manifest declares no dependencies, so nothing is left external by manifest.
    cwd: appDir,
    entry: Object.fromEntries(entries),
    outDir: join(appDir, 'dist'),
    clean: false,
    format: 'esm',
    platform: 'node',
    target: ELECTRON_NODE_TARGET,
    tsconfig: false,
    dts: false,
    sourcemap: false,
    minify: false,
    report: false,
    logLevel: 'warn',
    outExtensions: () => ({ js: '.js' }),
    deps: {
      neverBundle: (id: string) => id === 'electron' || isKeptImport(id) || UNSHIPPED_OPTIONAL_PEERS.has(id),
      onlyBundle: false,
    },
    // Module comments in the output name paths relative to the repository, never the build machine's.
    inputOptions: { cwd: repoRoot, preserveEntrySignatures: 'allow-extension' },
    outputOptions: {
      chunkFileNames: (chunk) => (pinnedNames.has(chunk.name) ? '[name].js' : 'chunks/[name]-[hash].js'),
      keepNames: true,
      strictExecutionOrder: true,
      codeSplitting: {
        groups: pinned.map(({ name, path }) => ({
          name,
          test: (id: string) => resolve(id) === path,
          includeDependenciesRecursively: false,
        })),
      },
    },
  });
  const chunks: Chunk[] = [];
  for (const bundle of handle.bundles) {
    for (const chunk of bundle.chunks) {
      if (chunk.type !== 'chunk') continue;
      chunks.push({
        fileName: chunk.fileName,
        isEntry: chunk.isEntry,
        code: chunk.code,
        imports: chunk.imports,
        dynamicImports: chunk.dynamicImports,
        modules: chunk.modules,
      });
    }
  }
  for (const chunk of chunks) {
    if (!existsSync(join(appDir, 'dist', chunk.fileName)))
      throw new Error(`Bundle did not write dist/${chunk.fileName}`);
  }
  const problems = bundleProblems(repoRoot, chunks);
  if (problems.length > 0) throw new Error(`The app bundle breaks its rules:\n  ${problems.join('\n  ')}`);
  return chunks.length;
}

/** Copy a kept package: its `package.json` plus `files`, or the whole directory. */
function copyKeptPackage(from: string, to: string, files: readonly string[] | undefined): void {
  // `dereference` matters: Yarn's tree is full of symlinks, and a symlink that
  // escapes the bundle is both a broken app and a codesign failure.
  if (files === undefined) {
    cpSync(from, to, { recursive: true, dereference: true });
    return;
  }
  mkdirSync(to, { recursive: true });
  cpSync(join(from, 'package.json'), join(to, 'package.json'));
  for (const file of files) {
    if (!existsSync(join(from, file))) throw new Error(`Kept package ${from} has no ${file}`);
    cpSync(join(from, file), join(to, file), { recursive: true, dereference: true });
  }
}

export interface StageResult {
  appDir: string;
  /** Regular files in the staged app. */
  fileCount: number;
  /** Files the bundler wrote under `app/dist` (entries, pinned modules, shared chunks). */
  bundleFiles: number;
  /** Packages copied into `app/node_modules`: APP_KEPT_PACKAGES and their closure. */
  keptPackages: string[];
  /** Platform-gated optionals that are not installed here — reported, never silent. */
  skippedOptional: string[];
  /** napi prebuilt packages deliberately left out; the payload ships once, in Resources/native. */
  excludedPrebuilt: string[];
  /** Count of examples/docs/test directories removed from kept packages. */
  prunedDirs: number;
  /** Count of .d.ts / source-map / tsbuildinfo files removed from kept packages. */
  prunedFiles: number;
  /** Excluded packages that arrived nested inside another package's node_modules. */
  prunedNested: string[];
}

export interface StageAppOptions {
  repoRoot: string;
  stageDir: string;
  /** Set only by the packaging command when it will Developer ID sign the app. */
  autoUpdates?: boolean;
  /** Target platform whose runtime build assets should be staged (defaults to `'darwin'`). */
  platform?: NodeJS.Platform;
}

/** Materialise the staged app at `stageDir` from `repoRoot`'s built packages. */
export async function stageApp(opts: StageAppOptions): Promise<StageResult> {
  const { stageDir } = opts;
  // The bundler reports module ids by real path; the layout rules compare them against paths under repoRoot.
  const repoRoot = realpathSync(opts.repoRoot);
  const desktopDir = join(repoRoot, 'packages', 'desktop');
  rmSync(stageDir, { recursive: true, force: true });
  mkdirSync(stageDir, { recursive: true });

  const source = readJson(join(desktopDir, 'package.json'));
  // No dependencies: the bundle and node_modules below are the complete runtime, and a declared dependency would
  // also make the bundler leave that package external.
  writeFileSync(
    join(stageDir, 'package.json'),
    `${JSON.stringify(
      {
        name: source?.name ?? '@mlx-node/desktop',
        productName: APP_NAME,
        version: source?.version ?? '0.0.0',
        private: true,
        type: 'module',
        main: APP_MAIN,
        autoUpdates: opts.autoUpdates === true,
      },
      null,
      2,
    )}\n`,
  );

  const bundleFiles = await bundleApp(repoRoot, stageDir);
  cpSync(join(desktopDir, APP_PRELOAD), join(stageDir, APP_PRELOAD));
  cpSync(join(desktopDir, APP_FRAME_PRELOAD), join(stageDir, APP_FRAME_PRELOAD));
  for (const [to, from] of Object.entries(APP_ASSET_DIRS)) {
    cpSync(workspacePath(repoRoot, from), join(stageDir, to), { recursive: true, dereference: true });
  }
  stageRuntimeBuildFiles(desktopDir, stageDir, opts.platform);

  const kept = runtimeClosure(repoRoot, Object.keys(APP_KEPT_PACKAGES));
  const modules = join(stageDir, 'node_modules');
  for (const name of kept.external) {
    copyKeptPackage(join(repoRoot, 'node_modules', name), join(modules, name), APP_KEPT_PACKAGES[name]?.files);
  }
  for (const name of kept.workspace) {
    const from = workspaceDirFor(repoRoot, name);
    if (from === null) continue;
    const pkg = readJson(join(from, 'package.json')) ?? {};
    // Only what the package declares, never the workspace's own node_modules.
    copyKeptPackage(from, join(modules, name), APP_KEPT_PACKAGES[name]?.files ?? workspaceShipEntries(name, pkg));
    if (name === '@mlx-node/core') {
      const binding = join(modules, name, 'index.cjs');
      writeFileSync(binding, scopeCoreNativeOverride(readFileSync(binding, 'utf8')));
    }
    if (name === '@mlx-node/genui') {
      const addon = join(from, genuiAddonFile(opts.platform));
      if (!existsSync(addon)) throw new Error(`Missing the genui addon ${addon}. Run: yarn build:native`);
      cpSync(addon, join(modules, name, genuiAddonFile(opts.platform)));
    }
  }
  const pruned = pruneNonRuntime(modules);
  const prunedNested = pruneExcludedNested(modules);

  const fileCount = countFiles(stageDir);
  assertAppFileBudget(fileCount);
  return {
    appDir: stageDir,
    fileCount,
    bundleFiles,
    keptPackages: [...kept.workspace, ...kept.external].sort(),
    skippedOptional: kept.skippedOptional,
    excludedPrebuilt: kept.excludedPrebuilt,
    prunedDirs: pruned.dirs,
    prunedFiles: pruned.files,
    prunedNested,
  };
}

/** The lines every packaging command prints about the staged app. */
export function describeStage(staged: StageResult): string[] {
  const lines = [
    `staged app: ${staged.fileCount} files (${staged.bundleFiles} bundled JS files, ${staged.keptPackages.length} kept packages: ${staged.keptPackages.join(', ')})`,
  ];
  if (staged.prunedDirs + staged.prunedFiles > 0) {
    lines.push(`  pruned ${staged.prunedDirs} docs/test dirs and ${staged.prunedFiles} .d.ts / source-map files`);
  }
  if (staged.prunedNested.length > 0) {
    lines.push(
      `  removed ${staged.prunedNested.join(', ')} from nested node_modules — copied by directory, not by name`,
    );
  }
  if (staged.excludedPrebuilt.length > 0) {
    lines.push(`  excluded ${staged.excludedPrebuilt.join(', ')} — payload ships once, in Resources/native`);
  }
  if (staged.skippedOptional.length > 0) {
    lines.push(`  skipped ${staged.skippedOptional.length} uninstalled optional deps (other platforms)`);
  }
  return lines;
}
