/** Windows ARM64 native runtime selection and packaged-layout checks. */

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

import { compareReleaseTags, MLX_AGENT_MIN_RELEASE, readAgentTag } from '../../agent/src/binary.js';
import { brokenAppImports } from './app-imports.js';
import { APP_RUNTIME_DIRS, APP_RUNTIME_FILES, GENUI_ADDON_FILES } from './app-layout.js';
import { checkPreloads, PayloadError } from './payload.js';

export const WINDOWS_ADDON = 'mlx-core.win32-arm64-msvc.node';

/**
 * The bundled agent and its release tag in `resources/native`, where `probeAgentInstall` (`@mlx-node/agent/binary`)
 * looks. Always required: a Microsoft Store build may not download an agent, so without them it has none. The app
 * refuses an agent below `MLX_AGENT_MIN_RELEASE`, so the package does too.
 */
export const WINDOWS_AGENT = 'mlx-agent.exe';
export const WINDOWS_AGENT_FILES = [WINDOWS_AGENT, `${WINDOWS_AGENT}.tag`] as const;

function assertWindowsAgent(dir: string, remedy: string): void {
  for (const file of WINDOWS_AGENT_FILES) {
    const path = join(dir, file);
    if (!existsSync(path) || statSync(path).size === 0) {
      throw new PayloadError(`Missing or empty bundled agent file: ${path}`, remedy);
    }
  }
  const tag = readAgentTag(join(dir, WINDOWS_AGENT)) ?? '';
  if (compareReleaseTags(tag, MLX_AGENT_MIN_RELEASE) < 0) {
    throw new PayloadError(
      `The bundled agent is "${tag}", but the app needs ${MLX_AGENT_MIN_RELEASE} or later`,
      remedy,
    );
  }
}

/** Bundle entries, kept packages and the Windows ARM64 native addons inside a staged Windows ARM64 app. */
export const WINDOWS_APP_RUNTIME_FILES = [
  ...APP_RUNTIME_FILES,
  `node_modules/@mlx-node/genui/${GENUI_ADDON_FILES.win32}`,
  'node_modules/@napi-rs/canvas-win32-arm64-msvc/skia.win32-arm64-msvc.node',
  'node_modules/@napi-rs/keyring-win32-arm64-msvc/keyring.win32-arm64-msvc.node',
] as const;

/** Required pdfjs-dist runtime asset directories inside a staged Windows ARM64 app. */
export const WINDOWS_APP_RUNTIME_DIRS = APP_RUNTIME_DIRS;

function hasNonEmptyRegularFile(dir: string): boolean {
  const stack: string[] = [dir];
  for (let current = stack.pop(); current !== undefined; current = stack.pop()) {
    for (const entry of readdirSync(current, { withFileTypes: true })) {
      const fullPath = join(current, entry.name);
      if (entry.isDirectory()) {
        stack.push(fullPath);
      } else if (entry.isFile() && statSync(fullPath).size > 0) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Fail closed if the staged/packaged Windows ARM64 app is missing a bundle entry, a bundle file one of its scripts
 * imports, a kept package, a native `.node` addon, or `pdfjs-dist` runtime assets.
 */
export function assertWindowsAppRuntimeAssets(appDir: string): void {
  const missing: string[] = [];
  for (const relPath of WINDOWS_APP_RUNTIME_FILES) {
    const fullPath = join(appDir, relPath);
    if (!existsSync(fullPath)) {
      missing.push(relPath);
      continue;
    }
    const stat = statSync(fullPath);
    if (!stat.isFile() || stat.size === 0) {
      missing.push(`${relPath}${stat.isFile() ? ' (empty)' : ' (not a file)'}`);
    }
  }
  for (const relDir of WINDOWS_APP_RUNTIME_DIRS) {
    const fullDir = join(appDir, relDir);
    if (!existsSync(fullDir) || !statSync(fullDir).isDirectory() || !hasNonEmptyRegularFile(fullDir)) {
      missing.push(relDir);
    }
  }
  missing.push(...brokenAppImports(appDir));
  if (missing.length > 0) {
    throw new PayloadError(
      `Packaged Windows app is missing required runtime assets in ${appDir}:\n  ${missing.join('\n  ')}`,
      'vp install on Windows ARM64 and repackage',
    );
  }
}

/** Keep the fixed names in sync with copyWindowsCudaRuntime in packages/core/build.ts. */
export const WINDOWS_RUNTIME_DLLS = [
  'cudart64_13.dll',
  'cublas64_13.dll',
  'cublasLt64_13.dll',
  'cufft64_12.dll',
  'cusolver64_12.dll',
  'cusparse64_12.dll',
  'nvJitLink_130_0.dll',
  'nvrtc64_130_0.dll',
  'cudnn64_9.dll',
  'cudnn_adv64_9.dll',
  'cudnn_cnn64_9.dll',
  'cudnn_engines_precompiled64_9.dll',
  'cudnn_engines_runtime_compiled64_9.dll',
  'cudnn_engines_tensor_ir64_9.dll',
  'cudnn_ext64_9.dll',
  'cudnn_graph64_9.dll',
  'cudnn_heuristic64_9.dll',
  'cudnn_ops64_9.dll',
  'openblas.dll',
] as const;

/** MLX's NVRTC header trees, from the addon build (`packages/core/include`). */
export const WINDOWS_NVRTC_HEADER_TREES = ['cccl', 'cute', 'cutlass'] as const;

/**
 * The only CUDA toolkit headers the app ships, beside {@link WINDOWS_NVRTC_HEADER_TREES}. The rest come from NVRTC's
 * bundled headers, which the addon installs per user at run time. CuTe's `cute/util/debug.hpp` includes
 * `cuda_runtime_api.h` unconditionally, CUTLASS includes `cuda_runtime.h`, and NVRTC's bundle has neither: without
 * them the qmm kernels do not compile.
 */
export const WINDOWS_NVRTC_RUNTIME_HEADERS = ['cuda_runtime_api.h', 'cuda_runtime.h'] as const;

/** The first NVRTC that can install its bundled CUDA headers (`nvrtcInstallBundledHeaders`). */
export const MIN_NVRTC_BUNDLED_HEADERS = { major: 13, minor: 3 } as const;

const NVRTC_DLL = 'nvrtc64_130_0.dll';
const NVRTC_INSTALL_EXPORT = 'nvrtcInstallBundledHeaders';
const NVRTC_BUILTINS_PREFIX = 'nvrtc-builtins64_';
const DLL_SUFFIX = '.dll';

/** `nvrtc-builtins64_134.dll` -> 13.4; `null` for any other name. */
export function parseNvrtcBuiltinsVersion(name: string): { major: number; minor: number } | null {
  const lower = name.toLowerCase();
  if (!lower.startsWith(NVRTC_BUILTINS_PREFIX) || !lower.endsWith(DLL_SUFFIX)) return null;
  const digits = lower.slice(NVRTC_BUILTINS_PREFIX.length, -DLL_SUFFIX.length);
  if (digits.length < 3) return null;
  for (let i = 0; i < digits.length; i++) {
    const ch = digits[i]!;
    if (ch < '0' || ch > '9') return null;
  }
  return { major: Number(digits.slice(0, 2)), minor: Number(digits.slice(2)) };
}

/**
 * Fail unless the NVRTC in `nativeDir` can install the bundled CUDA headers the app relies on, checked without running
 * it. The headers live in nvrtc-builtins, whose file name carries the NVRTC version; `nvrtc64_130_0.dll` names the one
 * builtins file it loads, so the pair must match, and exports the install call the addon looks up at run time.
 */
export function assertNvrtcBundledHeaders(nativeDir: string, runtimeFiles: readonly string[]): void {
  const builtins = runtimeFiles.filter((name) => name.toLowerCase().startsWith(NVRTC_BUILTINS_PREFIX));
  if (builtins.length !== 1) {
    throw new PayloadError(
      `Expected one NVRTC builtins DLL in ${nativeDir}, found ${builtins.length}: ${builtins.join(', ')}`,
      'ship the nvrtc-builtins DLL of the CUDA toolkit the addon was built with',
    );
  }
  const name = builtins[0]!;
  const version = parseNvrtcBuiltinsVersion(name);
  const { major, minor } = MIN_NVRTC_BUNDLED_HEADERS;
  if (version === null || version.major < major || (version.major === major && version.minor < minor)) {
    throw new PayloadError(
      `${name} is not NVRTC ${major}.${minor} or newer, the first with bundled CUDA headers`,
      `build the Windows addon with CUDA ${major}.${minor} or newer`,
    );
  }
  const nvrtc = readFileSync(join(nativeDir, NVRTC_DLL));
  if (!nvrtc.includes(name.toLowerCase())) {
    throw new PayloadError(
      `${join(nativeDir, NVRTC_DLL)} does not load ${name}: the two DLLs come from different NVRTC versions`,
      'copy both from the same CUDA toolkit bin directory',
    );
  }
  if (!nvrtc.includes(NVRTC_INSTALL_EXPORT)) {
    throw new PayloadError(
      `${join(nativeDir, NVRTC_DLL)} does not export ${NVRTC_INSTALL_EXPORT}`,
      `build the Windows addon with CUDA ${major}.${minor} or newer`,
    );
  }
}

export interface WindowsPayloadSource {
  nativeDir: string;
  /** Addon followed by every CUDA/cuDNN/OpenBLAS DLL, all relative to nativeDir. */
  runtimeFiles: string[];
  /** The CUDA toolkit's `include`; only {@link WINDOWS_NVRTC_RUNTIME_HEADERS} are shipped from it. */
  cudaIncludeDir: string;
  /** Holds {@link WINDOWS_AGENT_FILES}, as `fetch-agent.ts` writes them. */
  agentDir: string;
  wwwRoot: string;
  appDir: string;
}

/** Select versioned NVRTC builtins and the split cuDNN libraries without shipping unrelated DLLs. */
export function selectWindowsRuntimeFiles(names: readonly string[]): string[] {
  const available = new Set(names);
  const dynamic = [...available]
    .filter((name) => /^nvrtc-builtins64_.*\.dll$/i.test(name) || /^cudnn.*\.dll$/i.test(name))
    .sort();
  if (!available.has(WINDOWS_ADDON)) {
    throw new PayloadError(`Missing Windows native addon: ${WINDOWS_ADDON}`, 'yarn build:native on Windows ARM64');
  }
  const missing = WINDOWS_RUNTIME_DLLS.filter((name) => !available.has(name));
  if (missing.length > 0) {
    throw new PayloadError(`Missing Windows runtime DLLs: ${missing.join(', ')}`, 'yarn build:native');
  }
  if (!dynamic.some((name) => /^nvrtc-builtins64_.*\.dll$/i.test(name))) {
    throw new PayloadError('Missing the NVRTC builtins DLL', 'yarn build:native with CUDA 13.4');
  }
  const fixed = new Set<string>(WINDOWS_RUNTIME_DLLS);
  return [WINDOWS_ADDON, ...WINDOWS_RUNTIME_DLLS, ...dynamic.filter((name) => !fixed.has(name))];
}

export function resolveWindowsPayload(repoRoot: string, env: NodeJS.ProcessEnv = process.env): WindowsPayloadSource {
  const nativeDir = join(repoRoot, 'packages', 'core');
  const addon = join(nativeDir, WINDOWS_ADDON);
  if (!existsSync(addon)) {
    throw new PayloadError(`Missing native artifact: ${addon}`, 'yarn build:native on Windows ARM64');
  }
  if (statSync(addon).size === 0) {
    throw new PayloadError(`Native artifact is empty: ${addon}`, 'yarn build:native on Windows ARM64');
  }

  let runtimeFiles: string[];
  try {
    runtimeFiles = selectWindowsRuntimeFiles(readdirSync(nativeDir));
  } catch (error) {
    if (error instanceof PayloadError) {
      throw new PayloadError(`${error.message} in ${nativeDir}`, error.remedy);
    }
    throw error;
  }
  for (const file of runtimeFiles) {
    const path = join(nativeDir, file);
    if (!existsSync(path) || statSync(path).size === 0) {
      throw new PayloadError(`Missing or empty Windows runtime file: ${path}`, 'yarn build:native');
    }
  }
  assertNvrtcBundledHeaders(nativeDir, runtimeFiles);

  const cudaRoot = env.CUDA_PATH || env.CUDA_HOME;
  if (!cudaRoot) {
    throw new PayloadError(
      'CUDA_PATH is required to package the NVRTC runtime headers',
      'set CUDA_PATH to the Windows ARM64 CUDA 13.4 toolkit',
    );
  }
  const cudaIncludeDir = join(cudaRoot, 'include');
  for (const header of WINDOWS_NVRTC_RUNTIME_HEADERS) {
    if (!existsSync(join(cudaIncludeDir, header))) {
      throw new PayloadError(
        `CUDA runtime header not found: ${join(cudaIncludeDir, header)}`,
        'set CUDA_PATH to the Windows ARM64 CUDA 13.4 toolkit',
      );
    }
  }
  for (const name of WINDOWS_NVRTC_HEADER_TREES) {
    if (!existsSync(join(nativeDir, 'include', name))) {
      throw new PayloadError(
        `Missing NVRTC header tree: ${join(nativeDir, 'include', name)}`,
        'yarn build:native on Windows ARM64',
      );
    }
  }

  const wwwRoot = join(repoRoot, 'packages', 'dashboard', 'web');
  if (!existsSync(join(wwwRoot, 'index.html'))) {
    throw new PayloadError(
      `Dashboard SPA not built: ${join(wwwRoot, 'index.html')} is missing`,
      'yarn workspace @mlx-node/dashboard build:ui',
    );
  }

  const appDir = join(repoRoot, 'packages', 'desktop');
  if (!existsSync(join(appDir, 'dist', 'main', 'index.js'))) {
    throw new PayloadError(`Desktop main not built: ${join(appDir, 'dist', 'main', 'index.js')}`, 'yarn build:ts');
  }
  checkPreloads(appDir);

  const agentDir = join(appDir, 'out', 'agent');
  assertWindowsAgent(agentDir, 'yarn oxnode packages/desktop/scripts/fetch-agent.ts');

  return { nativeDir, runtimeFiles, cudaIncludeDir, agentDir, wwwRoot, appDir };
}

/** Read back the version and native payload from the directory produced by Electron Packager. */
export function readPackagedWindowsApp(appPath: string): { version: string; runtimeFiles: string[] } {
  const manifestPath = join(appPath, 'resources', 'app', 'package.json');
  if (!existsSync(join(appPath, 'Portato.exe')) || !existsSync(manifestPath)) {
    throw new PayloadError(
      `${appPath} is not a packaged Portato Windows app`,
      'run package-windows.ts and pass its appPath output',
    );
  }
  const version = (JSON.parse(readFileSync(manifestPath, 'utf8')) as { version?: unknown }).version;
  if (typeof version !== 'string') {
    throw new PayloadError(`${manifestPath} has no string version`, 'package-windows.ts --app-version <version>');
  }

  const nativeDir = join(appPath, 'resources', 'native');
  if (!existsSync(nativeDir)) {
    throw new PayloadError(`Packaged native runtime is missing: ${nativeDir}`, 'repackage');
  }
  const runtimeFiles = selectWindowsRuntimeFiles(readdirSync(nativeDir));
  for (const file of runtimeFiles) {
    const path = join(nativeDir, file);
    if (statSync(path).size === 0) throw new PayloadError(`Packaged runtime file is empty: ${path}`, 'repackage');
  }
  assertNvrtcBundledHeaders(nativeDir, runtimeFiles);
  assertWindowsAgent(nativeDir, 'repackage');
  const includeDir = join(nativeDir, 'include');
  for (const header of [
    ...WINDOWS_NVRTC_RUNTIME_HEADERS,
    join('cccl', 'cuda', '__cccl_config'),
    join('cute', 'config.hpp'),
    join('cutlass', 'version.h'),
  ]) {
    if (!existsSync(join(includeDir, header))) {
      throw new PayloadError(`Packaged NVRTC header is missing: ${join(includeDir, header)}`, 'repackage');
    }
  }
  // Any other toolkit header here would shadow NVRTC's bundled copy of it.
  const allowed = new Set<string>([...WINDOWS_NVRTC_HEADER_TREES, ...WINDOWS_NVRTC_RUNTIME_HEADERS]);
  const extra = readdirSync(includeDir).filter((name) => !allowed.has(name));
  if (extra.length > 0) {
    throw new PayloadError(
      `Packaged NVRTC include folder ${includeDir} has unexpected entries: ${extra.join(', ')}`,
      "repackage with package-windows.ts, which ships only MLX's header trees and the CUDA runtime headers",
    );
  }
  assertWindowsAppRuntimeAssets(join(appPath, 'resources', 'app'));
  return { version, runtimeFiles };
}
