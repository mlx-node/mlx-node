import { execFileSync } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, win32 } from 'node:path';

import { createCliLauncher, type DesktopCliConfig } from '../src/cli-launcher.js';

function hasDigits(value: string): boolean {
  if (value.length === 0) return false;
  for (const char of value) {
    if (char < '0' || char > '9') return false;
  }
  return true;
}

/** Accept the bare version and grok-branded banner emitted by supported agents. */
export function hasAgentVersionBanner(banner: string): boolean {
  const trimmed = banner.trim();
  const value = trimmed.startsWith('grok ') ? trimmed.slice('grok '.length) : trimmed;
  const separator = value.indexOf(' ');
  const version = separator === -1 ? value : value.slice(0, separator);
  const parts = version.split('.');
  const third = parts[2] ?? '';
  return (
    parts.length >= 3 &&
    hasDigits(parts[0]) &&
    hasDigits(parts[1]) &&
    third.length > 0 &&
    third[0] >= '0' &&
    third[0] <= '9'
  );
}

function findEnvCaseInsensitive(env: NodeJS.ProcessEnv, key: string): string | undefined {
  const upper = key.toUpperCase();
  for (const [k, value] of Object.entries(env)) {
    if (value !== undefined && k.toUpperCase() === upper) return value;
  }
  return undefined;
}

/**
 * Minimal, isolated environment for probing packaged native addons under Electron
 * running as Node (`ELECTRON_RUN_AS_NODE=1`). Explicitly omits
 * `NAPI_RS_NATIVE_LIBRARY_PATH` and `MLX_CORE_NATIVE_LIBRARY_PATH` so every
 * addon must resolve its own packaged binary rather than inheriting an override.
 */
export function packagedRuntimeProbeEnv(
  home: string,
  platform: NodeJS.Platform = process.platform,
  hostEnv: NodeJS.ProcessEnv = process.env,
): Record<string, string> {
  if (platform === 'win32') {
    const systemRoot =
      findEnvCaseInsensitive(hostEnv, 'SystemRoot') ?? findEnvCaseInsensitive(hostEnv, 'WINDIR') ?? 'C:\\Windows';
    const windir = findEnvCaseInsensitive(hostEnv, 'WINDIR') ?? systemRoot;
    return {
      ELECTRON_RUN_AS_NODE: '1',
      HOME: home,
      USERPROFILE: home,
      TEMP: home,
      TMP: home,
      APPDATA: win32.join(home, 'AppData', 'Roaming'),
      LOCALAPPDATA: win32.join(home, 'AppData', 'Local'),
      SystemRoot: systemRoot,
      WINDIR: windir,
      PATH: `${win32.join(systemRoot, 'System32')};${systemRoot}`,
    };
  }
  return {
    ELECTRON_RUN_AS_NODE: '1',
    HOME: home,
    PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
  };
}

/**
 * `LD_LIBRARY_PATH` for a probe subprocess on Linux when `driverLibraryDir` stands in for the NVIDIA driver, and
 * nothing otherwise. The Linux addon links `libcuda.so.1`, so on a GPU-less build or smoke runner every process that
 * can load it needs this; the shipped app and its CLI launcher never set it.
 */
export function driverLibraryEnv(
  platform: NodeJS.Platform,
  driverLibraryDir: string | undefined,
): Record<string, string> {
  return platform === 'linux' && driverLibraryDir !== undefined ? { LD_LIBRARY_PATH: driverLibraryDir } : {};
}

/** The environment of the packaged CLI subprocesses `verifyBundledCli` runs through the launcher. */
export function bundledCliProbeEnv(
  home: string,
  platform: NodeJS.Platform,
  driverLibraryDir?: string,
): Record<string, string> {
  return { PATH: '/usr/bin:/bin:/usr/sbin:/sbin', HOME: home, ...driverLibraryEnv(platform, driverLibraryDir) };
}

/**
 * Build an inline ESM smoke script that verifies every packaged native addon
 * and PDF rendering runtime asset inside `appDir`:
 *   1. `@napi-rs/keyring` loads and instantiates `AsyncEntry`
 *   2. `@mlx-node/genui` turns a settled ```ui fence into a `Badge` node
 *   3. `@napi-rs/canvas` renders a 4x4 `#123456` canvas and reads back exact RGBA pixels
 *   4. `pdfjs-dist` legacy main + worker modules load and `wasm`/`cmaps`/`standard_fonts` are non-empty
 *   5. the bundle's `dist/clairic-pdf.js` rasterizes a minimal 1-page `%PDF-1.4` to RGB24
 */
export function buildPackagedRuntimeProbeScript(appDir: string): string {
  const escapedAppDir = JSON.stringify(appDir);
  return `
import { readdirSync, realpathSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';

const appDir = realpathSync(resolve(${escapedAppDir}));
const appPrefix = appDir.endsWith(sep) ? appDir : appDir + sep;
const assertInsideApp = (label, filePath) => {
  const real = realpathSync(filePath);
  const inside =
    process.platform === 'win32'
      ? real.toLowerCase().startsWith(appPrefix.toLowerCase())
      : real.startsWith(appPrefix);
  if (!inside) {
    throw new Error(\`\${label} resolved outside packaged appDir (\${appDir}): \${real}\`);
  }
};
const req = createRequire(join(appDir, 'package.json'));

// 1. @napi-rs/keyring
assertInsideApp('@napi-rs/keyring', req.resolve('@napi-rs/keyring'));
const keyring = req('@napi-rs/keyring');
const entry = new keyring.AsyncEntry('mlx-package-smoke', 'unused');
if (typeof entry.getPassword !== 'function') {
  throw new Error('Keyring AsyncEntry.getPassword is not a function');
}

// 2. @mlx-node/genui
assertInsideApp('@mlx-node/genui', req.resolve('@mlx-node/genui'));
const genui = req('@mlx-node/genui');
const fence = '\\x60'.repeat(3);
const uiResult = new genui.UiDocs(null).update([
  { entry: 0, text: fence + 'ui\\n<Badge>ok</Badge>\\n' + fence, done: true },
]);
const uiOps = Array.isArray(uiResult?.ops) ? uiResult.ops : [];
if (!uiOps.some((op) => op.op === 'node' && op.node?.tag === 'Badge' && op.node?.text === 'ok')) {
  throw new Error(\`genui UiDocs.update returned no Badge node: \${JSON.stringify(uiResult)}\`);
}

// 3. @napi-rs/canvas
assertInsideApp('@napi-rs/canvas', req.resolve('@napi-rs/canvas'));
const canvasMod = req('@napi-rs/canvas');
const canvas = canvasMod.createCanvas(4, 4);
const ctx = canvas.getContext('2d');
ctx.fillStyle = '#123456';
ctx.fillRect(0, 0, 4, 4);
const pixels = ctx.getImageData(0, 0, 4, 4).data;
if (
  pixels.length !== 64 ||
  pixels[0] !== 18 ||
  pixels[1] !== 52 ||
  pixels[2] !== 86 ||
  pixels[3] !== 255
) {
  throw new Error(
    \`Canvas pixel check failed: length=\${pixels.length} pixel0=[\${pixels[0]},\${pixels[1]},\${pixels[2]},\${pixels[3]}]\`,
  );
}

// 4. pdfjs-dist legacy modules and runtime asset directories
const pdfjsPkg = req.resolve('pdfjs-dist/package.json');
assertInsideApp('pdfjs-dist', pdfjsPkg);
const pdfjsRoot = dirname(pdfjsPkg);
const pdfjs = await import(pathToFileURL(join(pdfjsRoot, 'legacy', 'build', 'pdf.mjs')).href);
const worker = await import(pathToFileURL(join(pdfjsRoot, 'legacy', 'build', 'pdf.worker.mjs')).href);
if (typeof pdfjs.getDocument !== 'function') {
  throw new Error('pdfjs-dist getDocument is not a function');
}
if (typeof worker.WorkerMessageHandler === 'undefined') {
  throw new Error('pdfjs-dist worker did not export WorkerMessageHandler');
}
function hasNonEmptyFile(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (hasNonEmptyFile(full)) return true;
    } else if (entry.isFile() && statSync(full).size > 0) {
      return true;
    }
  }
  return false;
}
for (const subdir of ['wasm', 'cmaps', 'standard_fonts']) {
  const dir = join(pdfjsRoot, subdir);
  if (!hasNonEmptyFile(dir)) {
    throw new Error(\`pdfjs-dist asset directory has no non-empty files: \${dir}\`);
  }
}

// 5. clairic-pdf end-to-end PDF rasterization, from the bundle
const clairicPdfPath = join(appDir, 'dist', 'clairic-pdf.js');
assertInsideApp('clairic-pdf', clairicPdfPath);
const { renderClairicDocuments } = await import(pathToFileURL(clairicPdfPath).href);

// Verify every CJS module and .node native addon loaded by createRequire came
// from inside the packaged appDir, never an ancestor checkout's node_modules.
for (const loaded of Object.keys(req.cache)) {
  assertInsideApp('loaded CJS module', loaded);
}

const content = '0 0 0.8 rg\\n10 10 40 20 re f\\n0 0 0 rg\\nBT /F1 12 Tf 10 40 Td (OK) Tj ET';
const objects = [
  '<< /Type /Catalog /Pages 2 0 R >>',
  '<< /Type /Pages /Kids [4 0 R] /Count 1 >>',
  '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 60] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>',
  \`<< /Length \${Buffer.byteLength(content, 'ascii')} >>\\nstream\\n\${content}\\nendstream\`,
];
let pdf = '%PDF-1.4\\n';
const offsets = [0];
for (let i = 0; i < objects.length; i++) {
  offsets.push(Buffer.byteLength(pdf, 'ascii'));
  pdf += \`\${i + 1} 0 obj\\n\${objects[i]}\\nendobj\\n\`;
}
const xrefOffset = Buffer.byteLength(pdf, 'ascii');
pdf += \`xref\\n0 \${objects.length + 1}\\n0000000000 65535 f \\n\`;
for (let i = 1; i <= objects.length; i++) {
  pdf += \`\${String(offsets[i]).padStart(10, '0')} 00000 n \\n\`;
}
pdf += \`trailer\\n<< /Size \${objects.length + 1} /Root 1 0 R >>\\nstartxref\\n\${xrefOffset}\\n%%EOF\\n\`;
const pdfDataUri = \`data:application/pdf;base64,\${Buffer.from(pdf, 'ascii').toString('base64')}\`;

const pages = await renderClairicDocuments({ documents: [pdfDataUri] });
if (
  !Array.isArray(pages) ||
  pages.length !== 1 ||
  pages[0].width <= 0 ||
  pages[0].height <= 0 ||
  pages[0].rgb.length !== pages[0].width * pages[0].height * 3
) {
  throw new Error('renderClairicDocuments did not return a valid rendered RGB page');
}
process.stdout.write(\`ok:\${pages[0].width}x\${pages[0].height}\\n\`);
`;
}

export interface PackagedNativeRuntimeOptions {
  executable: string;
  appDir: string;
  home: string;
  platform?: NodeJS.Platform;
  /** Linux only: where `libcuda.so.1` lives on a machine without the NVIDIA driver. */
  driverLibraryDir?: string;
}

/** The native runtime probe's environment. */
export function packagedNativeRuntimeEnv(options: PackagedNativeRuntimeOptions): Record<string, string> {
  const platform = options.platform ?? process.platform;
  return {
    ...packagedRuntimeProbeEnv(options.home, platform),
    ...driverLibraryEnv(platform, options.driverLibraryDir),
  };
}

/** Run an inline ESM probe inside the packaged Electron binary as Node; `accept` picks its `ok:` line. */
function runPackagedProbe(
  label: string,
  executable: string,
  script: string,
  env: Record<string, string>,
  accept: (output: string) => string | null,
): string {
  try {
    const output = execFileSync(executable, ['--input-type=module', '-e', script], {
      env,
      encoding: 'utf8',
      timeout: 60_000,
      maxBuffer: 1024 * 1024,
    }).trim();
    const line = accept(output);
    if (line === null) {
      throw new Error(`${label} probe returned unexpected output: ${output}`);
    }
    return line;
  } catch (error) {
    const stderr =
      typeof error === 'object' && error !== null && 'stderr' in error
        ? String((error as { stderr?: string | Buffer }).stderr ?? '').trim()
        : '';
    if (stderr !== '') {
      throw new Error(`${label} probe failed: ${error instanceof Error ? error.message : String(error)}\n${stderr}`, {
        cause: error,
      });
    }
    throw error;
  }
}

/** Run the native runtime smoke probe inside the packaged Electron binary as Node. */
export function verifyPackagedNativeRuntime(options: PackagedNativeRuntimeOptions): void {
  runPackagedProbe(
    'Packaged native runtime',
    options.executable,
    buildPackagedRuntimeProbeScript(options.appDir),
    packagedNativeRuntimeEnv(options),
    (output) => (output.startsWith('ok:') ? output : null),
  );
}

/**
 * The core-addon probe's environment: the isolated probe environment plus the one override the app itself sets
 * (`MLX_CORE_NATIVE_LIBRARY_PATH`, read by the staged core loader). `driverLibraryDir` names where `libcuda.so.1`
 * lives on a machine without the NVIDIA driver; the app never sets it.
 */
export function packagedCoreAddonProbeEnv(
  home: string,
  addon: string,
  driverLibraryDir?: string,
  hostEnv: NodeJS.ProcessEnv = process.env,
): Record<string, string> {
  return {
    ...packagedRuntimeProbeEnv(home, 'linux', hostEnv),
    MLX_CORE_NATIVE_LIBRARY_PATH: addon,
    ...driverLibraryEnv('linux', driverLibraryDir),
  };
}

/** Load `@mlx-node/core` from the packaged app and ask the addon which backend it found. */
export function buildPackagedCoreAddonProbeScript(appDir: string): string {
  return `
import { realpathSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve, sep } from 'node:path';

const appDir = realpathSync(resolve(${JSON.stringify(appDir)}));
const appPrefix = appDir.endsWith(sep) ? appDir : appDir + sep;
const req = createRequire(join(appDir, 'package.json'));
const entry = realpathSync(req.resolve('@mlx-node/core'));
if (!entry.startsWith(appPrefix)) {
  throw new Error(\`@mlx-node/core resolved outside packaged appDir (\${appDir}): \${entry}\`);
}
const core = req('@mlx-node/core');
if (typeof core.getRuntimeCapabilities !== 'function') {
  throw new Error('@mlx-node/core loaded without getRuntimeCapabilities: the native binding did not load');
}
const caps = core.getRuntimeCapabilities();
process.stdout.write(\`ok:\${caps.backend}\\n\`);
`;
}

export interface PackagedCoreAddonOptions {
  executable: string;
  appDir: string;
  addon: string;
  home: string;
  driverLibraryDir?: string;
}

/**
 * Load the packaged Linux addon (all of its NEEDED libraries must resolve) and query the backend. A runner has no
 * GPU, so `cpu` is the expected answer there and `cuda` on a DGX Spark; anything else, or an abort, fails.
 */
export function verifyPackagedCoreAddon(options: PackagedCoreAddonOptions): string {
  const line = runPackagedProbe(
    'Packaged core addon',
    options.executable,
    buildPackagedCoreAddonProbeScript(options.appDir),
    packagedCoreAddonProbeEnv(options.home, options.addon, options.driverLibraryDir),
    // The addon may log while it loads; the probe's verdict is its last line.
    (output) => {
      const last = output.split('\n').pop() ?? '';
      return last.startsWith('ok:') ? last : null;
    },
  );
  const backend = line.slice('ok:'.length);
  if (backend !== 'cuda' && backend !== 'cpu') {
    throw new Error(`The packaged core addon reported an unexpected backend: ${backend}`);
  }
  return backend;
}

/** Run the bundled agent binary itself and return its version. The Windows package has no launcher probe to do it. */
export function verifyPackagedAgent(agent: string, home: string, platform: NodeJS.Platform): string {
  const version = execFileSync(agent, ['--version'], {
    env: { ...packagedRuntimeProbeEnv(home, platform), MLX_AGENT_HOME: join(home, 'agent') },
    encoding: 'utf8',
    timeout: 30_000,
    maxBuffer: 256 * 1024,
  }).trim();
  if (!hasAgentVersionBanner(version)) throw new Error(`The packaged agent did not report its version: ${version}`);
  return version;
}

/** Where `verifyBundledCli` finds the packaged executable, resources and addon. */
export interface BundledCliLayout {
  executable: string;
  resourcesDir: string;
  addonFile: string;
  platform: NodeJS.Platform;
  /** Linux only: where `libcuda.so.1` lives on a machine without the NVIDIA driver. */
  driverLibraryDir?: string;
}

/** The launcher configuration the packaged app would write, for a packaged layout and a scratch home. */
export function bundledCliConfig(layout: BundledCliLayout, home: string): DesktopCliConfig {
  return {
    executable: layout.executable,
    entry: join(layout.resourcesDir, 'app', 'dist', 'cli.js'),
    nativeAddon: join(layout.resourcesDir, 'native', layout.addonFile),
    modelsDir: join(home, 'models'),
  };
}

/** Exercise the packaged CLI through the same launcher used by coding agents. */
export async function verifyBundledCli(layout: BundledCliLayout): Promise<void> {
  const home = await mkdtemp(join(tmpdir(), 'mlx-cli-package-check-'));
  const resources = layout.resourcesDir;
  try {
    const executable = layout.executable;
    const launcher = createCliLauncher(bundledCliConfig(layout, home), home, layout.platform);
    const path = await launcher.prepare();
    // --version enters the full agent runtime before exiting, so missing lazy
    // dependencies and native runtime incompatibilities cannot hide behind help.
    const env = bundledCliProbeEnv(home, layout.platform, layout.driverLibraryDir);
    const version = execFileSync(path, ['agent', '--version'], {
      env: { ...env, MLX_AGENT_HOME: join(home, 'agent') },
      encoding: 'utf8',
      timeout: 30_000,
      maxBuffer: 256 * 1024,
    }).trim();
    if (!hasAgentVersionBanner(version)) throw new Error(`The packaged agent did not report its version: ${version}`);
    // These enter the download modules and instantiate Keyring without reading
    // credentials or downloading anything. delegate --help never imports it.
    for (const args of [['download'], ['download', 'model'], ['download', 'dataset']]) {
      const help = execFileSync(path, [...args, '--help'], {
        env,
        encoding: 'utf8',
        timeout: 30_000,
        maxBuffer: 256 * 1024,
      });
      if (!help.includes('Usage:')) throw new Error(`The packaged ${args.join(' ')} did not report its usage`);
    }
    verifyPackagedNativeRuntime({
      executable,
      appDir: join(resources, 'app'),
      home,
      platform: layout.platform,
      driverLibraryDir: layout.driverLibraryDir,
    });
    console.log(
      `packaged CLI and native runtime verified without global Node/mlx (agent ${version}, Keyring, genui, Canvas, pdfjs-dist, Clairic PDF)`,
    );
  } finally {
    await rm(home, { recursive: true, force: true });
  }
}
