/**
 * Build `Portato-<version>-linux-arm64.deb` (DGX Spark) in packages/desktop/out.
 *
 *   yarn workspace @mlx-node/desktop package:linux                          local build, agent optional
 *   yarn workspace @mlx-node/desktop package:linux --app-version 0.0.26 --release
 *
 * `--release` is the Linux twin of macOS `--sign` without the signing: the bundled agent is required, the app is
 * stamped `autoUpdates: true`, and `resources/app-update.yml` is written. `--driver-lib-dir <dir>` names where
 * `libcuda.so.1` lives on a build machine without the NVIDIA driver; every packaged probe that can load the addon
 * gets it as `LD_LIBRARY_PATH`, and nothing ships it.
 *
 * Nothing CUDA is bundled: the addon links the device's system CUDA through RUNPATH `/usr/local/cuda/lib64`, and
 * NVRTC reads the three header trees from `include/` beside the addon. The app directory and the `.deb` paths are
 * written to `out/linux-package-result.json`.
 */

import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { packager } from '@electron/packager';

import { LINUX_CUDA_INCLUDE_DIRS } from '../../core/linux-cuda-include.js';
import { bundleGoogleClient, bundledGoogleClientLine } from '../src/google-client.js';
import { apparmorProfile, buildLinuxDeb, verifyLinuxDeb } from './linux-deb.js';
import {
  assertLinuxAppRuntimeAssets,
  LINUX_ADDON,
  LINUX_EXECUTABLE,
  readPackagedLinuxApp,
  resolveLinuxPayload,
} from './linux-payload.js';
import { PayloadError } from './payload.js';
import { assertSemver, linuxDebFileName, ReleaseVersionError } from './release-version.js';
import { stageApp } from './stage-app.js';
import { writeUpdaterConfig } from './update-artifacts.js';
import { verifyBundledCli, verifyPackagedCoreAddon } from './verify-cli.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const APP_DIR = resolve(HERE, '..');
const REPO_ROOT = resolve(APP_DIR, '..', '..');
const OUT = join(APP_DIR, 'out');
const STAGE = join(OUT, '.linux-stage');
const STAGE_APP = join(STAGE, 'app');
const RESULT_FILE = join(OUT, 'linux-package-result.json');
const RUNTIME_ROOTS = ['@mlx-node/server', '@mlx-node/dashboard', '@mlx-node/cli', 'electron-updater'];

export interface PackageLinuxArgs {
  appVersion: string;
  release: boolean;
  driverLibraryDir: string | undefined;
}

const SUPPORTED_FLAGS_REMEDY = 'supported flags: --app-version <ver>, --release, --driver-lib-dir <dir>';

function flagValue(argv: readonly string[], i: number, flag: string): { value: string | undefined; next: number } {
  const arg = argv[i]!;
  if (arg === flag) return { value: argv[i + 1], next: i + 1 };
  return { value: arg.slice(flag.length + 1), next: i };
}

/** Parse and validate CLI arguments for `package-linux.ts`. */
export function parsePackageLinuxArgs(argv: readonly string[], manifestVersion: string): PackageLinuxArgs {
  let release = false;
  let explicitAppVersion: string | null = null;
  let driverLibraryDir: string | undefined;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    if (arg === '--release') {
      release = true;
    } else if (arg === '--app-version' || arg.startsWith('--app-version=')) {
      const { value, next } = flagValue(argv, i, '--app-version');
      if (value === undefined || value === '' || value.startsWith('--')) {
        throw new PayloadError('--app-version needs a semver value', 'pass --app-version <MAJOR.MINOR.PATCH>');
      }
      explicitAppVersion = value;
      i = next;
    } else if (arg === '--driver-lib-dir' || arg.startsWith('--driver-lib-dir=')) {
      const { value, next } = flagValue(argv, i, '--driver-lib-dir');
      if (value === undefined || value.trim() === '' || value.startsWith('--')) {
        throw new PayloadError('--driver-lib-dir needs a directory', 'pass --driver-lib-dir <dir with libcuda.so.1>');
      }
      driverLibraryDir = value;
      i = next;
    } else {
      throw new PayloadError(`Unknown argument: ${arg}`, SUPPORTED_FLAGS_REMEDY);
    }
  }

  const appVersion = assertSemver(
    explicitAppVersion === null ? 'packages/desktop/package.json version' : '--app-version',
    explicitAppVersion ?? manifestVersion,
  );
  return { appVersion, release, driverLibraryDir };
}

function exitOnKnownError<T>(run: () => T): T {
  try {
    return run();
  } catch (error) {
    if (error instanceof PayloadError || error instanceof ReleaseVersionError) {
      console.error(`\n${error.message}\n\n  run: ${error.remedy}\n`);
      process.exit(1);
    }
    throw error;
  }
}

/** Stage `native/`: the addon, the NVRTC header trees beside it, and the bundled agent. */
function stageNative(addon: string, includeDir: string, release: boolean): string {
  const stagedNative = join(STAGE, 'native');
  mkdirSync(stagedNative, { recursive: true });
  cpSync(addon, join(stagedNative, LINUX_ADDON));
  for (const name of LINUX_CUDA_INCLUDE_DIRS) {
    cpSync(join(includeDir, name), join(stagedNative, 'include', name), { recursive: true });
  }

  const agentSrc = process.env.MLX_AGENT_PATH ?? join(OUT, 'agent', 'mlx-agent');
  const agentTagSrc = `${agentSrc}.tag`;
  if (existsSync(agentSrc)) {
    if (release && !existsSync(agentTagSrc)) {
      throw new PayloadError(
        `no ${agentTagSrc} beside the agent`,
        'yarn oxnode packages/desktop/scripts/fetch-agent.ts',
      );
    }
    cpSync(agentSrc, join(stagedNative, 'mlx-agent'));
    chmodSync(join(stagedNative, 'mlx-agent'), 0o755);
    if (existsSync(agentTagSrc)) cpSync(agentTagSrc, join(stagedNative, 'mlx-agent.tag'));
    else console.warn(`no ${agentTagSrc} — bundled agent reports as unversioned to update checks`);
    console.log(`bundled mlx-agent from ${agentSrc}`);
  } else if (release) {
    throw new PayloadError(`no mlx-agent at ${agentSrc}`, 'yarn oxnode packages/desktop/scripts/fetch-agent.ts');
  } else {
    console.log('no mlx-agent found — packaging without it (runtime download fallback)');
  }
  return stagedNative;
}

async function packageApp(appVersion: string, release: boolean): Promise<string> {
  const payload = exitOnKnownError(() => resolveLinuxPayload(REPO_ROOT));

  rmSync(STAGE, { recursive: true, force: true });
  const stagedNative = exitOnKnownError(() => stageNative(payload.addon, payload.includeDir, release));

  const staged = stageApp({
    repoRoot: REPO_ROOT,
    desktopDir: payload.appDir,
    stageDir: STAGE_APP,
    roots: RUNTIME_ROOTS,
    autoUpdates: release,
    platform: 'linux',
  });
  exitOnKnownError(() => assertLinuxAppRuntimeAssets(STAGE_APP));
  console.log(`staged ${staged.externalCount} external + ${staged.workspaceCount} workspace packages`);
  if (staged.skippedOptional.length > 0) {
    console.log(`  skipped ${staged.skippedOptional.length} uninstalled optional deps (other platforms)`);
  }

  console.log('packaging Linux ARM64…');
  const [packagedPath] = await packager({
    dir: STAGE_APP,
    out: OUT,
    platform: 'linux',
    arch: 'arm64',
    appVersion,
    executableName: LINUX_EXECUTABLE,
    overwrite: true,
    asar: false,
    extraResource: [stagedNative, payload.wwwRoot],
    prune: false,
  });
  if (!packagedPath) throw new Error('Electron Packager returned no Linux app directory');
  if (!existsSync(join(packagedPath, LINUX_EXECUTABLE))) {
    throw new Error(`packager returned ${packagedPath} but it has no ${LINUX_EXECUTABLE} — the layout changed`);
  }
  // The staged closure is about as large as the app; the runner's disk holds one of them at a time.
  rmSync(STAGE, { recursive: true, force: true });

  const resources = join(packagedPath, 'resources');
  rmSync(join(resources, 'www'), { recursive: true, force: true });
  cpSync(join(resources, 'web'), join(resources, 'www'), { recursive: true });
  rmSync(join(resources, 'web'), { recursive: true, force: true });
  writeFileSync(join(resources, 'apparmor-profile'), apparmorProfile());
  // Gmail's Google client, from this build's env. Without it the app still ships, and Gmail reads as unavailable.
  console.log(bundledGoogleClientLine(bundleGoogleClient(resources, process.env)));
  if (release) writeUpdaterConfig(resources);
  return packagedPath;
}

async function main(): Promise<void> {
  if (process.platform !== 'linux' || process.arch !== 'arm64') {
    console.error('\nLinux packaging must run with ARM64 Node.js on Linux ARM64 (glibc).\n');
    process.exit(1);
  }

  const manifest = JSON.parse(readFileSync(join(APP_DIR, 'package.json'), 'utf8')) as { version: string };
  const { appVersion, release, driverLibraryDir } = exitOnKnownError(() =>
    parsePackageLinuxArgs(process.argv.slice(2), manifest.version),
  );
  const iconPath = join(APP_DIR, 'build', 'icon.png');

  const appPath = await packageApp(appVersion, release);
  const packaged = exitOnKnownError(() => readPackagedLinuxApp(appPath));
  if (packaged.version !== appVersion) {
    throw new Error(`Packaged app version ${packaged.version} does not match --app-version ${appVersion}`);
  }

  const resources = join(appPath, 'resources');
  const executable = join(appPath, LINUX_EXECUTABLE);
  await verifyBundledCli({
    executable,
    resourcesDir: resources,
    addonFile: LINUX_ADDON,
    platform: 'linux',
    driverLibraryDir,
  });
  const home = mkdtempSync(join(tmpdir(), 'mlx-linux-core-check-'));
  try {
    const backend = verifyPackagedCoreAddon({
      executable,
      appDir: join(resources, 'app'),
      addon: join(resources, 'native', LINUX_ADDON),
      home,
      driverLibraryDir,
    });
    console.log(`packaged core addon loaded (backend ${backend})`);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }

  console.log('packaging Linux ARM64 .deb…');
  const debPath = join(OUT, linuxDebFileName(appVersion));
  exitOnKnownError(() => {
    buildLinuxDeb({ appPath, debPath, version: appVersion, iconPath });
    verifyLinuxDeb({ debPath, expectedVersion: appVersion, release });
  });

  writeFileSync(
    RESULT_FILE,
    `${JSON.stringify({ appPath, debPath, version: appVersion, platform: 'linux', arch: 'arm64', release }, null, 2)}\n`,
  );
  console.log(
    `\n${appPath}\n${debPath}\n\n  result: ${RESULT_FILE}\n  verify: yarn oxnode packages/desktop/scripts/verify-linux-bundle.ts "${appPath}" --runtime\n`,
  );
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main();
}
