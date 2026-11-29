/**
 * Release gate for the packaged Linux ARM64 app (`out/Portato-linux-arm64`, or `/opt/Portato` once installed).
 *
 *   usage: yarn oxnode packages/desktop/scripts/verify-linux-bundle.ts <appDir> [--runtime] [--driver-lib-dir <dir>]
 *
 *   [1/5] required files exist and are not empty
 *   [2/5] every ELF file in the tree is AArch64
 *   [3/5] the addon's dynamic section: the CUDA libraries it needs, the RUNPATH that finds them, no NCCL, no static TLS
 *   [4/5] no CUDA runtime library is bundled (the device's system CUDA provides them)
 *   [5/5] no ELF file carries a build-machine RUNPATH/RPATH
 *
 * `--runtime` then runs the packaged Electron as Node: the CLI launcher, the bundled agent, the download commands,
 * the native modules, and a load of the core addon. `--driver-lib-dir` names where `libcuda.so.1` lives on a machine
 * without the NVIDIA driver; the addon links it and cannot load otherwise, so every one of those probes gets it.
 *
 * Everything above `main()` is pure: text or bytes in, verdict out. Only `main()` reads the tree and runs `readelf`,
 * which is Linux binutils: on any other host the gate fails, saying so.
 */

import { spawnSync } from 'node:child_process';
import {
  closeSync,
  lstatSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  rmSync,
  statSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

import { LINUX_CUDA_HEADER_MARKERS } from '../../core/linux-cuda-include.js';
import { isBundledCudaRuntime, LINUX_ADDON, LINUX_EXECUTABLE } from './linux-payload.js';
import { verifyBundledCli, verifyPackagedCoreAddon } from './verify-cli.js';

// ---------------------------------------------------------------------------
// Pure: ELF header
// ---------------------------------------------------------------------------

const EM_AARCH64 = 183;
const ELF_HEADER_BYTES = 20;

/**
 * Classify a file by the first 20 bytes of its ELF header. `null` when it is not an ELF file at all; `'other'` for an
 * ELF that is not 64-bit little-endian AArch64, including one too short to say.
 */
export function readElfMachine(header: Buffer): 'aarch64' | 'other' | null {
  if (header.length < 4 || header[0] !== 0x7f || header[1] !== 0x45 || header[2] !== 0x4c || header[3] !== 0x46) {
    return null;
  }
  if (header.length < ELF_HEADER_BYTES) return 'other';
  const elfClass64 = header[4] === 2;
  const littleEndian = header[5] === 1;
  if (!elfClass64 || !littleEndian) return 'other';
  return header.readUInt16LE(18) === EM_AARCH64 ? 'aarch64' : 'other';
}

// ---------------------------------------------------------------------------
// Pure: readelf output
// ---------------------------------------------------------------------------

export interface ElfDynamic {
  needed: string[];
  runpath: string[];
  rpath: string[];
  /** `DF_STATIC_TLS` in `FLAGS`: the object needs static TLS, which `dlopen` into Node cannot always provide. */
  staticTls: boolean;
}

/** The `[...]` value of a `readelf -d` line, or null. */
function bracketValue(rest: string): string | null {
  const open = rest.indexOf('[');
  const close = rest.lastIndexOf(']');
  return open === -1 || close <= open ? null : rest.slice(open + 1, close);
}

function whitespaceTokens(text: string): string[] {
  const tokens: string[] = [];
  let current = '';
  for (const char of text) {
    if (char === ' ' || char === '\t') {
      if (current !== '') tokens.push(current);
      current = '';
    } else {
      current += char;
    }
  }
  if (current !== '') tokens.push(current);
  return tokens;
}

/**
 * Parse `readelf -d` output. Each entry line reads `0x… (TAG)  value`; `NEEDED`, `RUNPATH` and `RPATH` carry a
 * bracketed value, `FLAGS` a list of flag names.
 */
export function parseElfDynamic(readelfDynamic: string): ElfDynamic {
  const result: ElfDynamic = { needed: [], runpath: [], rpath: [], staticTls: false };
  for (const line of readelfDynamic.split('\n')) {
    const open = line.indexOf('(');
    const close = line.indexOf(')', open + 1);
    if (open === -1 || close === -1) continue;
    const tag = line.slice(open + 1, close);
    const rest = line.slice(close + 1);
    if (tag === 'NEEDED') {
      const value = bracketValue(rest);
      if (value !== null) result.needed.push(value);
    } else if (tag === 'RUNPATH' || tag === 'RPATH') {
      const value = bracketValue(rest);
      if (value !== null) {
        const target = tag === 'RUNPATH' ? result.runpath : result.rpath;
        for (const entry of value.split(':')) if (entry !== '') target.push(entry);
      }
    } else if (tag === 'FLAGS' && whitespaceTokens(rest).includes('STATIC_TLS')) {
      result.staticTls = true;
    }
  }
  return result;
}

/** Parse `readelf -r` output for initial-exec TLS relocations, the ones that need static TLS at `dlopen`. */
export function parseElfRelocFlags(readelfRelocs: string): { staticTls: boolean } {
  for (const line of readelfRelocs.split('\n')) {
    if (!line.includes('R_AARCH64_TLS')) continue;
    if (whitespaceTokens(line).some((token) => token.startsWith('R_AARCH64_TLS_TPREL'))) return { staticTls: true };
  }
  return { staticTls: false };
}

// ---------------------------------------------------------------------------
// Pure: verdicts
// ---------------------------------------------------------------------------

/** Files `[1/5]` requires, relative to the app directory. `app-update.yml` belongs only to an auto-updating build. */
export function requiredBundleFiles(autoUpdates: boolean): string[] {
  return [
    LINUX_EXECUTABLE,
    'chrome-sandbox',
    'resources/app/package.json',
    'resources/app/dist/main/index.js',
    'resources/app/dist/preload/index.cjs',
    'resources/app/build/icon.png',
    'resources/app/build/tray.png',
    'resources/app/build/tray@2x.png',
    `resources/native/${LINUX_ADDON}`,
    ...LINUX_CUDA_HEADER_MARKERS.map((marker) => `resources/native/include/${marker}`),
    'resources/native/mlx-agent',
    'resources/native/mlx-agent.tag',
    'resources/www/index.html',
    'resources/apparmor-profile',
    ...(autoUpdates ? ['resources/app-update.yml'] : []),
  ];
}

/** Files that must also be executable. */
export const EXECUTABLE_BUNDLE_FILES = [LINUX_EXECUTABLE, 'resources/native/mlx-agent'] as const;

const CUDA_RUNPATH = '/usr/local/cuda/lib64';

/** What is wrong with the addon's dynamic section, one message per problem (the same rules as ci.yml). */
export function addonDynamicProblems(dynamic: ElfDynamic, relocs: { staticTls: boolean }): string[] {
  const problems: string[] = [];
  for (const library of ['libcudart.so.13', 'libcudnn.so.9']) {
    if (!dynamic.needed.includes(library)) problems.push(`missing NEEDED ${library}`);
  }
  if (!dynamic.runpath.some((entry) => entry === CUDA_RUNPATH || entry === `${CUDA_RUNPATH}/`)) {
    problems.push(`RUNPATH does not contain ${CUDA_RUNPATH}`);
  }
  for (const library of dynamic.needed) {
    if (library.includes('libnccl.so')) problems.push(`links ${library}`);
  }
  if (dynamic.staticTls || relocs.staticTls) {
    problems.push('needs static TLS (FLAGS STATIC_TLS or R_AARCH64_TLS_TPREL relocations), which fails dlopen in Node');
  }
  return problems;
}

/** Search-path entries that name the build machine rather than the installed tree. */
export function searchPathLeaks(paths: readonly string[], workspace: string | undefined): string[] {
  return paths.filter(
    (path) =>
      path.startsWith('/home/') ||
      path.includes('/target/') ||
      (workspace !== undefined && workspace !== '' && path.startsWith(workspace)),
  );
}

export interface VerifyLinuxBundleOptions {
  appDir: string;
  runtime: boolean;
  driverLibraryDir: string | undefined;
}

export const USAGE = 'usage: verify-linux-bundle <appDir> [--runtime] [--driver-lib-dir <dir>]';

/** Parse the command line. A string is a usage error to print. */
export function parseVerifyLinuxBundleArgs(argv: readonly string[]): VerifyLinuxBundleOptions | string {
  let appDir: string | undefined;
  let runtime = false;
  let driverLibraryDir: string | undefined;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    if (arg === '--runtime') {
      runtime = true;
    } else if (arg === '--driver-lib-dir') {
      const value = argv[++i];
      if (value === undefined || value === '' || value.startsWith('--')) return '--driver-lib-dir needs a directory';
      driverLibraryDir = value;
    } else if (arg.startsWith('--')) {
      return `unknown option: ${arg}`;
    } else if (appDir === undefined) {
      appDir = arg;
    } else {
      return `unexpected argument: ${arg}`;
    }
  }
  if (appDir === undefined) return 'missing <appDir>';
  return { appDir, runtime, driverLibraryDir };
}

// ---------------------------------------------------------------------------
// I/O
// ---------------------------------------------------------------------------

function note(tag: 'ok' | 'FAIL' | 'info', message: string): void {
  console.log(`  ${tag.padEnd(8)} ${message}`);
}

function readelf(args: string[], file: string): string {
  const result = spawnSync('readelf', [...args, file], { encoding: 'utf-8', maxBuffer: 1024 * 1024 * 1024 });
  if (result.error !== undefined) throw result.error;
  if (result.status !== 0) {
    throw new Error(`readelf ${args.join(' ')} ${file} exited ${result.status}: ${(result.stderr ?? '').trim()}`);
  }
  return result.stdout ?? '';
}

/** Every regular file under `root`, symlinks not followed. */
function regularFiles(root: string): string[] {
  const files: string[] = [];
  const stack = [root];
  for (let dir = stack.pop(); dir !== undefined; dir = stack.pop()) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) stack.push(path);
      else if (entry.isFile()) files.push(path);
    }
  }
  return files.sort();
}

function elfHeader(path: string): Buffer {
  const header = Buffer.alloc(ELF_HEADER_BYTES);
  const fd = openSync(path, 'r');
  try {
    const read = readSync(fd, header, 0, ELF_HEADER_BYTES, 0);
    return header.subarray(0, read);
  } finally {
    closeSync(fd);
  }
}

function autoUpdatesOf(appDir: string): boolean {
  try {
    const manifest = JSON.parse(readFileSync(join(appDir, 'resources', 'app', 'package.json'), 'utf-8')) as {
      autoUpdates?: unknown;
    };
    return manifest.autoUpdates === true;
  } catch {
    return false;
  }
}

export async function main(argv: readonly string[], env: NodeJS.ProcessEnv): Promise<number> {
  const parsed = parseVerifyLinuxBundleArgs(argv);
  if (typeof parsed === 'string') {
    console.error(parsed);
    console.error(USAGE);
    return 2;
  }
  const { appDir, runtime, driverLibraryDir } = parsed;
  if (!existsDirectory(appDir)) {
    console.error(`not a directory: ${appDir}`);
    console.error(USAGE);
    return 2;
  }
  const probe = spawnSync('readelf', ['--version'], { encoding: 'utf-8' });
  if (probe.error !== undefined || probe.status !== 0) {
    console.error('readelf (GNU binutils) is required; this gate runs on the Linux build and smoke runners');
    return 2;
  }

  let fail = false;
  console.log(`==> ${appDir}`);

  console.log('[1/5] required files exist and are not empty');
  const autoUpdates = autoUpdatesOf(appDir);
  note('info', `autoUpdates: ${autoUpdates}`);
  for (const rel of requiredBundleFiles(autoUpdates)) {
    const path = join(appDir, rel);
    let size = -1;
    try {
      const stat = statSync(path);
      size = stat.isFile() ? stat.size : -1;
    } catch {
      size = -1;
    }
    if (size <= 0) {
      note('FAIL', `${size === 0 ? 'empty' : 'missing'}: ${rel}`);
      fail = true;
    }
  }
  for (const rel of EXECUTABLE_BUNDLE_FILES) {
    try {
      if ((statSync(join(appDir, rel)).mode & 0o111) === 0) {
        note('FAIL', `not executable: ${rel}`);
        fail = true;
      }
    } catch {
      // Reported as missing above.
    }
  }

  console.log('[2/5] every ELF file is AArch64');
  const files = regularFiles(appDir);
  const elfFiles: string[] = [];
  for (const file of files) {
    if (lstatSync(file).size < 4) continue;
    const machine = readElfMachine(elfHeader(file));
    if (machine === null) continue;
    elfFiles.push(file);
    if (machine !== 'aarch64') {
      note('FAIL', `not an AArch64 ELF: ${relative(appDir, file)}`);
      fail = true;
    }
  }
  note('info', `scanned ${files.length} files, ${elfFiles.length} ELF`);
  if (elfFiles.length === 0) {
    note('FAIL', 'found no ELF file at all -- wrong path?');
    fail = true;
  }

  const dynamicTexts = new Map<string, string>();
  for (const file of elfFiles) {
    try {
      dynamicTexts.set(file, readelf(['-d', '-W'], file));
    } catch (error) {
      note('FAIL', `readelf -d failed on ${relative(appDir, file)}: ${(error as Error).message}`);
      fail = true;
    }
  }

  console.log('[3/5] addon dynamic section');
  const addon = join(appDir, 'resources', 'native', LINUX_ADDON);
  const dynamicText = dynamicTexts.get(addon);
  if (dynamicText !== undefined) {
    for (const line of dynamicText.split('\n')) if (line.trim() !== '') console.log(`    ${line}`);
    const problems = addonDynamicProblems(
      parseElfDynamic(dynamicText),
      parseElfRelocFlags(readelf(['-r', '-W'], addon)),
    );
    for (const problem of problems) note('FAIL', `${LINUX_ADDON}: ${problem}`);
    if (problems.length > 0) fail = true;
    else note('ok', `${LINUX_ADDON} links the system CUDA through ${CUDA_RUNPATH}`);
  } else {
    note('FAIL', `${LINUX_ADDON} is missing or not an ELF file`);
    fail = true;
  }

  console.log('[4/5] no bundled CUDA runtime');
  for (const file of files) {
    if (isBundledCudaRuntime(basename(file))) {
      note('FAIL', `bundles a CUDA library: ${relative(appDir, file)}`);
      fail = true;
    }
  }

  console.log('[5/5] no build-machine paths in RUNPATH/RPATH');
  for (const [file, text] of dynamicTexts) {
    const dynamic = parseElfDynamic(text);
    const leaks = searchPathLeaks([...dynamic.runpath, ...dynamic.rpath], env.GITHUB_WORKSPACE);
    if (leaks.length > 0) {
      note('FAIL', `${relative(appDir, file)} searches ${leaks.join(':')}`);
      fail = true;
    }
  }

  if (runtime) {
    console.log('[runtime] packaged Electron as Node');
    const executable = join(appDir, LINUX_EXECUTABLE);
    const resourcesDir = join(appDir, 'resources');
    try {
      await verifyBundledCli({ executable, resourcesDir, addonFile: LINUX_ADDON, platform: 'linux', driverLibraryDir });
      note('ok', 'CLI launcher, bundled agent, download commands, native modules');
    } catch (error) {
      note('FAIL', `CLI and native modules: ${error instanceof Error ? error.message : String(error)}`);
      fail = true;
    }
    const home = mkdtempSync(join(tmpdir(), 'mlx-linux-core-probe-'));
    try {
      const backend = verifyPackagedCoreAddon({
        executable,
        appDir: join(resourcesDir, 'app'),
        addon,
        home,
        driverLibraryDir,
      });
      note('ok', `core addon loaded: ok:${backend}`);
    } catch (error) {
      note('FAIL', `core addon: ${error instanceof Error ? error.message : String(error)}`);
      fail = true;
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  }

  console.log('');
  if (fail) {
    console.log('BUNDLE GATE: FAIL');
    return 1;
  }
  console.log('BUNDLE GATE: PASS');
  return 0;
}

function existsDirectory(path: string): boolean {
  try {
    return statSync(path).isDirectory();
  } catch {
    return false;
  }
}

// Guarded so the parsers above can be imported by a test without the gate running.
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  process.exit(await main(process.argv.slice(2), process.env));
}
