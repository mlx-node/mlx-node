/** Linux ARM64 (DGX Spark) native payload selection and packaged-layout checks. */

import { existsSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

import { LINUX_CUDA_HEADER_MARKERS, LINUX_CUDA_INCLUDE_DIRS } from '../../core/linux-cuda-include.js';
import { brokenAppImports } from './app-imports.js';
import { APP_RUNTIME_DIRS, APP_RUNTIME_FILES } from './app-layout.js';
import { checkSpa, hasNonEmptyRegularFile, PayloadError } from './payload.js';

export const LINUX_ADDON = 'mlx-core.linux-arm64-gnu.node';
/** The executable name packager writes and the `.deb` installs as `/opt/Portato/portato`. */
export const LINUX_EXECUTABLE = 'portato';

/** A floor, not a checksum: catches a truncated or placeholder artifact. */
const LINUX_ADDON_MIN_BYTES = 40 * 1024 * 1024;

/** Bundle entries, kept packages and the Linux ARM64 native addons inside a staged Linux ARM64 app. */
export const LINUX_APP_RUNTIME_FILES = [
  ...APP_RUNTIME_FILES,
  'node_modules/@napi-rs/canvas-linux-arm64-gnu/skia.linux-arm64-gnu.node',
  'node_modules/@napi-rs/keyring-linux-arm64-gnu/keyring.linux-arm64-gnu.node',
] as const;

/** Required pdfjs-dist runtime asset directories inside a staged Linux ARM64 app. */
export const LINUX_APP_RUNTIME_DIRS = APP_RUNTIME_DIRS;

/** Named library by library rather than `libcu*`, which would also catch `libcurl` and `libcups`. */
const CUDA_LIBRARY_PREFIXES = [
  'libcuda.',
  'libcudart',
  'libcudnn',
  'libcublas',
  'libcufft',
  'libcufile',
  'libcurand',
  'libcusolver',
  'libcusparse',
  'libcupti',
  'libnvrtc',
  'libnvJitLink',
  'libnvblas',
] as const;

/** A CUDA, NVRTC, nvJitLink or cuDNN shared library, by file name. The device's system CUDA owns all of them. */
export function isBundledCudaRuntime(fileName: string): boolean {
  return fileName.includes('.so') && CUDA_LIBRARY_PREFIXES.some((prefix) => fileName.startsWith(prefix));
}

export interface LinuxPayloadSource {
  /** `packages/core/mlx-core.linux-arm64-gnu.node`. */
  addon: string;
  /** `packages/core/include`, the NVRTC header trees from the same build as the addon. */
  includeDir: string;
  /** The built SPA, copied to `resources/www`. */
  wwwRoot: string;
  /** `packages/desktop`. */
  appDir: string;
}

function isNonEmptyFile(path: string): boolean {
  return existsSync(path) && statSync(path).isFile() && statSync(path).size > 0;
}

/**
 * Fail closed if the staged/packaged Linux ARM64 app is missing a bundle entry, a bundle file one of its scripts
 * imports, a kept package, a native `.node` addon, or `pdfjs-dist` runtime assets.
 */
export function assertLinuxAppRuntimeAssets(appDir: string): void {
  const missing: string[] = [];
  for (const relPath of LINUX_APP_RUNTIME_FILES) {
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
  for (const relDir of LINUX_APP_RUNTIME_DIRS) {
    const fullDir = join(appDir, relDir);
    if (!existsSync(fullDir) || !statSync(fullDir).isDirectory() || !hasNonEmptyRegularFile(fullDir)) {
      missing.push(relDir);
    }
  }
  missing.push(...brokenAppImports(appDir));
  if (missing.length > 0) {
    throw new PayloadError(
      `Packaged Linux app is missing required runtime assets in ${appDir}:\n  ${missing.join('\n  ')}`,
      'vp install on Linux ARM64 (glibc) and repackage',
    );
  }
}

/** The header markers missing under `includeDir`, relative to it. */
export function missingLinuxCudaHeaders(includeDir: string): string[] {
  return LINUX_CUDA_HEADER_MARKERS.filter((marker) => !isNonEmptyFile(join(includeDir, marker)));
}

/**
 * Resolve and validate everything the Linux package needs, or throw with the command that produces the missing piece.
 * No CUDA library is collected: the device's system CUDA provides them, and the runtime looks for the three NVRTC
 * header trees in `include/` beside the loaded `.node`.
 */
export function resolveLinuxPayload(repoRoot: string): LinuxPayloadSource {
  const nativeDir = join(repoRoot, 'packages', 'core');
  const addon = join(nativeDir, LINUX_ADDON);
  if (!existsSync(addon)) {
    throw new PayloadError(`Missing native artifact: ${addon}`, 'yarn build:native on Linux ARM64');
  }
  const { size } = statSync(addon);
  if (size < LINUX_ADDON_MIN_BYTES) {
    throw new PayloadError(
      `${LINUX_ADDON} is ${size} bytes, under the ${LINUX_ADDON_MIN_BYTES}-byte floor — truncated or a placeholder`,
      'yarn build:native on Linux ARM64',
    );
  }

  const includeDir = join(nativeDir, 'include');
  for (const name of LINUX_CUDA_INCLUDE_DIRS) {
    if (!existsSync(join(includeDir, name)) || !statSync(join(includeDir, name)).isDirectory()) {
      throw new PayloadError(
        `Missing NVRTC header tree: ${join(includeDir, name)}`,
        'yarn build:native on Linux ARM64',
      );
    }
  }
  const missingHeaders = missingLinuxCudaHeaders(includeDir);
  if (missingHeaders.length > 0) {
    throw new PayloadError(
      `NVRTC header tree ${includeDir} is missing ${missingHeaders.join(', ')}`,
      'yarn build:native on Linux ARM64',
    );
  }

  const wwwRoot = join(repoRoot, 'packages', 'dashboard', 'web');
  checkSpa(wwwRoot);

  const appDir = join(repoRoot, 'packages', 'desktop');
  if (!existsSync(join(appDir, 'dist', 'main', 'index.js'))) {
    throw new PayloadError(`Desktop main not built: ${join(appDir, 'dist', 'main', 'index.js')}`, 'yarn build:ts');
  }
  if (!existsSync(join(appDir, 'dist', 'preload', 'index.cjs'))) {
    throw new PayloadError(`Preload not built: ${join(appDir, 'dist', 'preload', 'index.cjs')}`, 'yarn build:ts');
  }

  return { addon, includeDir, wwwRoot, appDir };
}

/** Read back the version from the directory produced by Electron Packager, and check its native payload. */
export function readPackagedLinuxApp(appPath: string): { version: string } {
  const manifestPath = join(appPath, 'resources', 'app', 'package.json');
  if (!existsSync(join(appPath, LINUX_EXECUTABLE)) || !existsSync(manifestPath)) {
    throw new PayloadError(
      `${appPath} is not a packaged Portato Linux app`,
      'run package-linux.ts and pass its appPath output',
    );
  }
  const version = (JSON.parse(readFileSync(manifestPath, 'utf8')) as { version?: unknown }).version;
  if (typeof version !== 'string') {
    throw new PayloadError(`${manifestPath} has no string version`, 'package-linux.ts --app-version <version>');
  }
  const nativeDir = join(appPath, 'resources', 'native');
  if (!isNonEmptyFile(join(nativeDir, LINUX_ADDON))) {
    throw new PayloadError(`Packaged native addon is missing or empty: ${join(nativeDir, LINUX_ADDON)}`, 'repackage');
  }
  const missingHeaders = missingLinuxCudaHeaders(join(nativeDir, 'include'));
  if (missingHeaders.length > 0) {
    throw new PayloadError(
      `Packaged NVRTC headers are missing under ${join(nativeDir, 'include')}: ${missingHeaders.join(', ')}`,
      'repackage',
    );
  }
  assertLinuxAppRuntimeAssets(join(appPath, 'resources', 'app'));
  return { version };
}
