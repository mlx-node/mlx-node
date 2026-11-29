/**
 * Build a self-contained app directory for `@electron/packager` to copy.
 *
 * Why this exists rather than pointing packager at `packages/desktop`:
 *
 * `prune: true` walks the dependency tree with flora-colossus starting from the
 * app dir, and Yarn hoists workspace dependencies to the REPO ROOT. So
 * `packages/desktop/node_modules` contains only `@types` and packager dies with
 * `Failed to locate module "@mlx-node/lm"`. Turning pruning off does not help —
 * it would then copy that same 2.8 MB of type packages and none of the runtime
 * dependencies, producing an app that packages cleanly and fails on first launch.
 * Copying the root tree instead is not an option either: it is 920 MB.
 *
 * So the closure is computed explicitly and copied. The result is deterministic,
 * needs no network, and ships exactly the versions that were tested — an
 * `npm install --omit=dev` into a staging dir would re-resolve against the
 * registry and could ship something nobody ran.
 */

import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { APP_NAME } from '../src/app-name.js';

export const RUNTIME_BUILD_FILES = ['iconTemplate.png', 'iconTemplate@2x.png'] as const;
export const WINDOWS_RUNTIME_BUILD_FILES = ['icon.ico', 'iconTemplate.png', 'iconTemplate@2x.png'] as const;
export const LINUX_RUNTIME_BUILD_FILES = ['icon.png', 'tray.png', 'tray@2x.png'] as const;

export function runtimeBuildFiles(platform: NodeJS.Platform = 'darwin'): readonly string[] {
  if (platform === 'win32') return WINDOWS_RUNTIME_BUILD_FILES;
  if (platform === 'linux') return LINUX_RUNTIME_BUILD_FILES;
  return RUNTIME_BUILD_FILES;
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
 * The `files` list is the one place a package declares its runtime assets (the dashboard's `skills` bundle, for one),
 * so staging cannot drift from it. A package without one, or with an entry that is not a plain top-level name, is
 * refused rather than guessed at.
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
 * Dashboard-only payloads can omit the cloud-LLM provider SDKs: nothing in a
 * local-inference app ever opens one. The desktop bundle also includes the
 * full CLI, so a closure rooted at @mlx-node/cli retains them in case a
 * workspace dependency legitimately reaches one. Nested package pruning uses
 * the same rule.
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
 * `tsc -b`'s incremental state. 75 MB of the staged tree, and the single largest
 * line item in it — `drizzle-orm` ships 17.8 MB of `.d.ts` + `.map` against
 * 7.6 MB of executable code.
 *
 * Narrow on purpose, in both directions:
 *
 *  - `.d.ts`/`.d.cts`/`.d.mts` only, never plain `.ts`. Node 22+ executes `.ts`
 *    directly, so a package whose entry point resolves into `src/*.ts` would stop
 *    working; a declaration file has no runtime form to resolve to. Verified: no
 *    file in the staged tree imports a `.d.ts` specifier.
 *  - `.map` matched only behind a code extension. A stray `foo.map` could be a
 *    package's own data; `foo.js.map` cannot be anything but a source map.
 *    Verified: all 6571 `.map` files in the staged tree are `*.{js,cjs,mjs,ts,
 *    cts,mts,css}.map`.
 *
 * Nothing reads them here. Neither Electron nor this app enables source maps
 * (no `--enable-source-maps`, no `setSourceMapsEnabled`), and a `//#
 * sourceMappingURL` pointing at a file that is gone is ignored rather than
 * fatal even when they are on — the cost is a stack frame that names the emitted
 * line instead of the source one. `.tsbuildinfo` is worse than dead weight: it
 * is a build-layout record with no consumer inside a shipped app.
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

/**
 * Recurses through nested `node_modules` as well. Yarn hoists most of the tree,
 * but not all of it, and skipping nested copies once left the biggest single
 * duplicate — three copies of typebox — untouched.
 */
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
 * `runtimeClosure` decides by NAME while the copy above happens by DIRECTORY,
 * and the two disagree wherever Yarn could not hoist. This rule exists because
 * a dependency once carried its own `node_modules/@smithy/node-http-handler` —
 * the exclusion list refused the package and staging shipped it anyway, a rule
 * that reports success and does nothing.
 *
 * Today the walk usually finds nothing. It stays as insurance: nesting is a
 * resolution outcome, and the same version bump that moves an SDK down one
 * level would put the whole package back with no diff to explain it.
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

export interface StageResult {
  appDir: string;
  externalCount: number;
  workspaceCount: number;
  /** Platform-gated optionals that are not installed here — reported, never silent. */
  skippedOptional: string[];
  /** napi prebuilt packages deliberately left out; the payload ships once, in Resources/native. */
  excludedPrebuilt: string[];
  /** Cloud-LLM SDKs dropped because nothing local-inference can reach them; see CLOUD_PROVIDER_SDKS. */
  excludedProviderSdk: string[];
  /** Count of examples/docs/test directories removed from staged packages. */
  prunedDirs: number;
  /** Count of .d.ts / source-map / tsbuildinfo files removed from the staged tree. */
  prunedFiles: number;
  /** Excluded packages that arrived nested inside another package's node_modules. */
  prunedNested: string[];
}

export interface StageAppOptions {
  repoRoot: string;
  desktopDir: string;
  stageDir: string;
  roots: string[];
  /** Set only by the packaging command when it will Developer ID sign the app. */
  autoUpdates?: boolean;
  /** Target platform whose runtime build assets should be staged (defaults to `'darwin'`). */
  platform?: NodeJS.Platform;
}

/**
 * Materialise the staged app at `stageDir`.
 *
 * `roots` are the runtime entry dependencies — what the three entries actually
 * import, not what `packages/desktop/package.json` happens to declare.
 */
export function stageApp(opts: StageAppOptions): StageResult {
  const { repoRoot, desktopDir, stageDir } = opts;
  rmSync(stageDir, { recursive: true, force: true });
  mkdirSync(stageDir, { recursive: true });

  cpSync(join(desktopDir, 'dist'), join(stageDir, 'dist'), { recursive: true });
  stageRuntimeBuildFiles(desktopDir, stageDir, opts.platform);

  const source = readJson(join(desktopDir, 'package.json'));
  // Dependencies are stripped from the staged manifest on purpose. node_modules
  // below is already the complete resolved closure, and leaving the field in
  // would invite packager (or a future reader) to try to re-resolve it in a tree
  // that has no root to hoist from.
  writeFileSync(
    join(stageDir, 'package.json'),
    `${JSON.stringify(
      {
        name: source?.name ?? '@mlx-node/desktop',
        productName: APP_NAME,
        version: source?.version ?? '0.0.0',
        private: true,
        type: 'module',
        main: 'dist/main/index.js',
        autoUpdates: opts.autoUpdates === true,
      },
      null,
      2,
    )}\n`,
  );

  const { external, workspace, skippedOptional, excludedPrebuilt, excludedProviderSdk } = runtimeClosure(
    repoRoot,
    opts.roots,
  );
  const modules = join(stageDir, 'node_modules');

  for (const name of external) {
    // `dereference` matters: Yarn's tree is full of symlinks, and a symlink that
    // escapes the bundle is both a broken app and a codesign failure.
    cpSync(join(repoRoot, 'node_modules', name), join(modules, name), {
      recursive: true,
      dereference: true,
    });
  }

  for (const name of workspace) {
    const from = workspaceDirFor(repoRoot, name);
    if (from === null) continue;
    const to = join(modules, name);
    mkdirSync(to, { recursive: true });
    cpSync(join(from, 'package.json'), join(to, 'package.json'));
    // Only what the package declares. Notably NOT the workspace's own
    // node_modules, which is where a second copy of a hoisted dependency (and a
    // second Electron) would sneak in.
    for (const entry of workspaceShipEntries(name, readJson(join(from, 'package.json')) ?? {})) {
      if (existsSync(join(from, entry))) {
        cpSync(join(from, entry), join(to, entry), { recursive: true, dereference: true });
      }
    }
    if (name === '@mlx-node/core') {
      const binding = join(to, 'index.cjs');
      writeFileSync(binding, scopeCoreNativeOverride(readFileSync(binding, 'utf8')));
    }
  }

  // The app's own `dist` is pruned too: `tsc -b` emits `.d.ts` + `.d.ts.map`
  // beside every entry, and none of it is reachable once the app is running.
  const pruned = pruneNonRuntime(modules);
  pruneNonRuntime(join(stageDir, 'dist'), pruned);
  // A CLI-rooted closure keeps the provider SDKs; nested copies must survive the same way.
  const prunedNested = pruneExcludedNested(modules, opts.roots.includes('@mlx-node/cli'));

  return {
    appDir: stageDir,
    externalCount: external.length,
    workspaceCount: workspace.length,
    skippedOptional,
    excludedPrebuilt,
    excludedProviderSdk,
    prunedDirs: pruned.dirs,
    prunedFiles: pruned.files,
    prunedNested,
  };
}
