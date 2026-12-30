/**
 * What the packaged app directory (`Contents/Resources/app`, `resources/app`) holds. `stage-app.ts` builds it as one
 * bundle under `dist/` plus the few packages a bundler cannot carry, and the payload checks of every platform read
 * the same lists.
 */

/** One file of a workspace package's build output. */
export interface WorkspaceFile {
  package: string;
  file: string;
}

/** `package.json` `main`. */
export const APP_MAIN = 'dist/main/index.js';

/** The window preload: sandboxed CommonJS that requires only `electron`, copied as tsc emits it. */
export const APP_PRELOAD = 'dist/preload/index.cjs';

/** The frame preload of Peek's web and local sessions: the same kind of file, copied the same way. */
export const APP_FRAME_PRELOAD = 'dist/preload/frame.cjs';

/**
 * Every module the app starts by path, keyed by its path under `app/dist` without `.js`. `src/main/paths.ts` names
 * the desktop ones and the CLI.
 */
export const APP_ENTRIES: Readonly<Record<string, WorkspaceFile>> = {
  'main/index': { package: '@mlx-node/desktop', file: 'dist/main/index.js' },
  // utilityProcess.fork from MAIN.
  'control-panel/index': { package: '@mlx-node/desktop', file: 'dist/control-panel/index.js' },
  'inference/index': { package: '@mlx-node/desktop', file: 'dist/inference/index.js' },
  // utilityProcess.fork from MAIN with allowLoadingUnsignedLibraries: the 1Password helper.
  'onepassword/index': { package: '@mlx-node/desktop', file: 'dist/onepassword/index.js' },
  // ~/.mlx-node/bin/mlx, `mlx agent update` from MAIN, and `mlx serve` spawned by `mlx agent` from process.argv[1].
  cli: { package: '@mlx-node/cli', file: 'dist/cli.js' },
  // Started by path from the dashboard runtime (Worker) and by the agent (MCP servers); see APP_PINNED_MODULES.
  'worker/db-worker': { package: '@mlx-node/dashboard', file: 'dist/worker/db-worker.js' },
  'chat/web/server': { package: '@mlx-node/dashboard', file: 'dist/chat/web/server.js' },
  'chat/gmail/server': { package: '@mlx-node/dashboard', file: 'dist/chat/gmail/server.js' },
  'chat/imessage/server': { package: '@mlx-node/dashboard', file: 'dist/chat/imessage/server.js' },
  'chat/github/server': { package: '@mlx-node/dashboard', file: 'dist/chat/github/server.js' },
  'chat/browser/server': { package: '@mlx-node/dashboard', file: 'dist/chat/browser/server.js' },
  'chat/logins/server': { package: '@mlx-node/dashboard', file: 'dist/chat/logins/server.js' },
  'chat/personal/server': { package: '@mlx-node/dashboard', file: 'dist/chat/personal/server.js' },
  // Imported by path by the packaged runtime probe (verify-cli.ts) to render a PDF with the shipped pdfjs and canvas.
  'clairic-pdf': { package: '@mlx-node/lm', file: 'dist/clairic-pdf.js' },
};

/**
 * Modules that find files next to themselves with `new URL(…, import.meta.url)`. Each one gets a chunk of its own at
 * the path it has in its package, so `app/` stands where the package root stands: `runtime.js` reads
 * `../package.json` (the app manifest) and starts `./worker/db-worker.js`, `chat/service.js` hands the agent
 * `./web/server.js`, `./gmail/server.js`, `./imessage/server.js`, `./github/server.js`, `./browser/server.js`,
 * `./logins/server.js` and `./personal/server.js`, `chat/skills/manifest.js` reads `../../../skills/`, and
 * `commands/delegate.js` reads `../../assets/mlx-delegate.md`.
 */
export const APP_PINNED_MODULES: Readonly<Record<string, WorkspaceFile>> = {
  runtime: { package: '@mlx-node/dashboard', file: 'dist/runtime.js' },
  'chat/service': { package: '@mlx-node/dashboard', file: 'dist/chat/service.js' },
  'chat/skills/manifest': { package: '@mlx-node/dashboard', file: 'dist/chat/skills/manifest.js' },
  'commands/delegate': { package: '@mlx-node/cli', file: 'dist/commands/delegate.js' },
};

/** Directories copied into the app as files, keyed by their path under `app/`. */
export const APP_ASSET_DIRS: Readonly<Record<string, WorkspaceFile>> = {
  // sha256-checked against skills/manifest.json by chat/skills/manifest.js.
  skills: { package: '@mlx-node/dashboard', file: 'skills' },
  // Bundled read-only agent profile loaded by `mlx delegate` via commands/delegate.js.
  assets: { package: '@mlx-node/cli', file: 'assets' },
};

export interface KeptPackage {
  why: string;
  /** Paths under the package root to ship beside `package.json`; the whole package when absent. */
  files?: readonly string[];
}

/**
 * Packages that stay files under `app/node_modules`, with their dependency closure (platform `.node` packages).
 * Everything else the entries import is bundled; `electron` comes from the runtime.
 */
export const APP_KEPT_PACKAGES: Readonly<Record<string, KeptPackage>> = {
  '@mlx-node/core': {
    why: 'napi loader that finds its addon through MLX_CORE_NATIVE_LIBRARY_PATH (patched at staging); the .node ships once, in Resources/native',
  },
  '@mlx-node/genui': {
    why: 'napi loader beside its .node; staging copies the one .node of the target platform (GENUI_ADDON_FILES)',
    files: ['index.cjs'],
  },
  '@napi-rs/keyring': { why: 'napi loader that requires its platform .node package by name' },
  '@napi-rs/canvas': { why: 'napi loader that requires its platform .node package by name' },
  '@1password/sdk': {
    why: 'the 1Password helper imports it at its first Connect; its core, @1password/sdk-core, reads core_bg.wasm from beside its own file',
  },
  'pdfjs-dist': {
    why: 'clairic-pdf requires it through createRequire with the Electron marker hidden, and passes its cmaps, fonts and wasm to pdfjs by path',
    files: ['LICENSE', 'legacy/build/pdf.mjs', 'legacy/build/pdf.worker.mjs', 'cmaps', 'standard_fonts', 'wasm'],
  },
};

/**
 * The `@mlx-node/genui` addon of each target the app ships, as napi names it in `packages/genui`. It sits beside the
 * loader in `node_modules/@mlx-node/genui`.
 */
export const GENUI_ADDON_FILES = {
  darwin: 'mlx-genui.darwin-arm64.node',
  linux: 'mlx-genui.linux-arm64-gnu.node',
  win32: 'mlx-genui.win32-arm64-msvc.node',
} as const;

/** Directories that must hold at least one non-empty file in every packaged app. */
export const APP_RUNTIME_DIRS = [
  'node_modules/pdfjs-dist/wasm',
  'node_modules/pdfjs-dist/cmaps',
  'node_modules/pdfjs-dist/standard_fonts',
] as const;

/** Files every packaged app must hold, whatever the platform. */
export const APP_RUNTIME_FILES: readonly string[] = [
  'package.json',
  APP_PRELOAD,
  APP_FRAME_PRELOAD,
  ...Object.keys(APP_ENTRIES).map((name) => `dist/${name}.js`),
  ...Object.keys(APP_PINNED_MODULES).map((name) => `dist/${name}.js`),
  'skills/manifest.json',
  'assets/mlx-delegate.md',
  ...Object.keys(APP_KEPT_PACKAGES).map((name) => `node_modules/${name}/package.json`),
  'node_modules/@mlx-node/core/index.cjs',
  'node_modules/@mlx-node/genui/index.cjs',
  'node_modules/pdfjs-dist/legacy/build/pdf.mjs',
  'node_modules/pdfjs-dist/legacy/build/pdf.worker.mjs',
];

/**
 * Most regular files a staged app may hold. A bundled app holds a few hundred (pdfjs cmaps are most of them); the
 * loose `node_modules` tree it replaced held about 4,100, each one a separate install and uninstall step in NSIS.
 */
export const APP_MAX_FILES = 1000;
