/**
 * Build and verify `Portato-<version>-linux-arm64.deb` with `dpkg-deb`, the Linux twin of `windows-nsis.ts`.
 *
 *   opt/Portato/                          the Electron Packager output, unchanged
 *   usr/bin/portato -> /opt/Portato/portato
 *   usr/share/applications/portato.desktop
 *   usr/share/icons/hicolor/512x512/apps/portato.png
 *   DEBIAN/control, postinst, postrm
 *
 * CUDA is neither bundled nor a dependency: the device's system CUDA 13 and cuDNN 9 provide it. The maintainer scripts
 * follow electron-builder's: `chrome-sandbox` is setuid only where user namespaces do not work, and an AppArmor profile
 * grants the app `userns` on Ubuntu 24.04, which blocks unprivileged user namespaces for everything else. The app never
 * runs with `--no-sandbox`.
 */

import { execFileSync, spawnSync } from 'node:child_process';
import {
  chmodSync,
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  renameSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';

import { LINUX_CUDA_HEADER_MARKERS } from '../../core/linux-cuda-include.js';
import { APP_NAME } from '../src/app-name.js';
import { isBundledCudaRuntime, LINUX_ADDON, LINUX_EXECUTABLE } from './linux-payload.js';
import { PayloadError } from './payload.js';
import { debPackageVersion, ReleaseVersionError } from './release-version.js';

export const DEB_PACKAGE = 'portato';
export const LINUX_INSTALL_DIR = `/opt/${APP_NAME}`;
export const DEB_ARCHITECTURE = 'arm64';
export const DEB_MAINTAINER = 'mlx-node <https://github.com/mlx-node/mlx-node/issues>';
export const DEB_HOMEPAGE = 'https://github.com/mlx-node/mlx-node';
export const APPARMOR_PROFILE_TARGET = `/etc/apparmor.d/${DEB_PACKAGE}`;

/**
 * electron-builder's Electron `.deb` list, then the other libraries the Electron binary links, then the BLAS/LAPACK the
 * addon links. Ubuntu 24.04 renamed four of them for 64-bit `time_t` (`t64`); each alternative keeps 22.04 working.
 */
export const DEB_DEPENDS = [
  'libgtk-3-0t64 | libgtk-3-0',
  'libnotify4',
  'libnss3',
  'libxss1',
  'libxtst6',
  'xdg-utils',
  'libatspi2.0-0t64 | libatspi2.0-0',
  'libuuid1',
  'libsecret-1-0',
  'libgbm1',
  'libasound2t64 | libasound2',
  'libcups2t64 | libcups2',
  'libxkbcommon0',
  'libdrm2',
  'libblas3 | libblas.so.3',
  'liblapack3 | liblapack.so.3',
] as const;

const DEB_DESKTOP_FILE = `./usr/share/applications/${DEB_PACKAGE}.desktop`;
const DEB_ICON_FILE = `./usr/share/icons/hicolor/512x512/apps/${DEB_PACKAGE}.png`;
const DEB_LAUNCHER = `./usr/bin/${DEB_PACKAGE}`;
const DEB_APP_ROOT = `.${LINUX_INSTALL_DIR}/`;

export function debControl(options: { version: string; installedSizeKiB: number }): string {
  return [
    `Package: ${DEB_PACKAGE}`,
    `Version: ${debPackageVersion(options.version)}`,
    `Architecture: ${DEB_ARCHITECTURE}`,
    `Maintainer: ${DEB_MAINTAINER}`,
    `Installed-Size: ${options.installedSizeKiB}`,
    `Depends: ${DEB_DEPENDS.join(', ')}`,
    'Section: devel',
    'Priority: optional',
    `Homepage: ${DEB_HOMEPAGE}`,
    `Description: ${APP_NAME}`,
    ' Local AI inference for NVIDIA DGX Spark. Needs the system CUDA 13 toolkit and cuDNN 9 under /usr/local/cuda.',
    '',
  ].join('\n');
}

export function desktopEntry(): string {
  return [
    '[Desktop Entry]',
    'Type=Application',
    `Name=${APP_NAME}`,
    'Comment=Local AI inference',
    `Exec=${LINUX_INSTALL_DIR}/${LINUX_EXECUTABLE} %U`,
    `Icon=${DEB_PACKAGE}`,
    'Terminal=false',
    'Categories=Development;',
    `StartupWMClass=${APP_NAME}`,
    '',
  ].join('\n');
}

/** Same profile electron-builder installs: unconfined, plus the user namespaces Chromium's sandbox needs. */
export function apparmorProfile(): string {
  return [
    'abi <abi/4.0>,',
    'include <tunables/global>',
    '',
    `profile "${DEB_PACKAGE}" "${LINUX_INSTALL_DIR}/${LINUX_EXECUTABLE}" flags=(unconfined) {`,
    '  userns,',
    '',
    `  include if exists <local/${DEB_PACKAGE}>`,
    '}',
    '',
  ].join('\n');
}

const NOT_IN_CHROOT = '! { [ -x /usr/bin/ischroot ] && /usr/bin/ischroot; }';
const APPARMOR_ENABLED =
  'command -v apparmor_status >/dev/null 2>&1 && apparmor_status --enabled >/dev/null 2>&1 && command -v apparmor_parser >/dev/null 2>&1';

export function postinstScript(): string {
  const source = `${LINUX_INSTALL_DIR}/resources/apparmor-profile`;
  return [
    '#!/bin/sh',
    'set -e',
    '',
    'case "$1" in',
    '  configure)',
    '    # setuid chrome-sandbox only where user namespaces do not work at all.',
    '    if [ -L /proc/self/ns/user ] && unshare --user true 2>/dev/null; then',
    `      chmod 0755 '${LINUX_INSTALL_DIR}/chrome-sandbox'`,
    '    else',
    `      chmod 4755 '${LINUX_INSTALL_DIR}/chrome-sandbox'`,
    '    fi',
    '',
    '    # Ubuntu 24.04 blocks unprivileged user namespaces unless a profile grants them. Older AppArmor rejects',
    '    # abi/4.0, and the app runs there without the profile.',
    `    if ${APPARMOR_ENABLED}; then`,
    `      if apparmor_parser --skip-kernel-load --debug '${source}' >/dev/null 2>&1; then`,
    `        cp -f '${source}' '${APPARMOR_PROFILE_TARGET}'`,
    `        if ${NOT_IN_CHROOT}; then`,
    `          apparmor_parser --replace --write-cache --skip-read-cache '${APPARMOR_PROFILE_TARGET}' ||`,
    `            echo "${DEB_PACKAGE}: could not load ${APPARMOR_PROFILE_TARGET}" >&2`,
    '        fi',
    '      else',
    `        echo "${DEB_PACKAGE}: this AppArmor does not accept the bundled profile; skipping it" >&2`,
    '      fi',
    '    fi',
    '',
    '    if command -v update-desktop-database >/dev/null 2>&1; then',
    '      update-desktop-database -q /usr/share/applications || true',
    '    fi',
    '    if command -v gtk-update-icon-cache >/dev/null 2>&1; then',
    '      gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true',
    '    fi',
    '    ;;',
    'esac',
    '',
    'exit 0',
    '',
  ].join('\n');
}

/** Acts only on `remove`/`purge`: on `upgrade` the new package's postinst replaces the profile. */
export function postrmScript(): string {
  return [
    '#!/bin/sh',
    'set -e',
    '',
    'case "$1" in',
    '  remove|purge)',
    `    if [ -f '${APPARMOR_PROFILE_TARGET}' ]; then`,
    `      if ${APPARMOR_ENABLED} && ${NOT_IN_CHROOT}; then`,
    `        apparmor_parser --remove '${APPARMOR_PROFILE_TARGET}' || true`,
    '      fi',
    `      rm -f '${APPARMOR_PROFILE_TARGET}'`,
    '    fi',
    '    if command -v update-desktop-database >/dev/null 2>&1; then',
    '      update-desktop-database -q /usr/share/applications || true',
    '    fi',
    '    ;;',
    'esac',
    '',
    'exit 0',
    '',
  ].join('\n');
}

function requireDpkgDeb(): void {
  const probe = spawnSync('dpkg-deb', ['--version'], { encoding: 'utf-8' });
  if (probe.error !== undefined || probe.status !== 0) {
    throw new PayloadError('dpkg-deb was not found', 'build the Linux package on Debian or Ubuntu (dpkg-deb)');
  }
}

/**
 * Give every directory `0755` and every file `0644` at least, and return the tree's size in KiB (each file rounded
 * up, as dpkg-gencontrol counts). A `0700` directory under /opt would hide the app from its user.
 */
function normalizeTree(root: string): number {
  let kib = 0;
  const stack = [root];
  for (let dir = stack.pop(); dir !== undefined; dir = stack.pop()) {
    chmodSync(dir, statSync(dir).mode | 0o755);
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) {
        stack.push(path);
      } else if (entry.isFile()) {
        const stat = lstatSync(path);
        chmodSync(path, stat.mode | 0o644);
        kib += Math.ceil(stat.size / 1024);
      } else {
        kib += 1;
      }
    }
  }
  return kib;
}

export interface BuildLinuxDebOptions {
  appPath: string;
  debPath: string;
  version: string;
  iconPath: string;
}

/**
 * Build the `.deb` from the packaged app directory. The app is moved into the package tree beside `debPath` and back
 * rather than copied, so the runner does not hold a second copy of a ~1 GB app; both must be on one filesystem.
 */
export function buildLinuxDeb(options: BuildLinuxDebOptions): { debPath: string } {
  requireDpkgDeb();
  const appPath = resolve(options.appPath);
  const debPath = resolve(options.debPath);
  if (!existsSync(join(appPath, LINUX_EXECUTABLE))) {
    throw new PayloadError(`${appPath} is not a packaged Portato Linux app`, 'run package-linux.ts first');
  }
  if (!existsSync(options.iconPath) || statSync(options.iconPath).size === 0) {
    throw new PayloadError(
      `Missing or empty Linux icon: ${options.iconPath}`,
      'yarn workspace @mlx-node/desktop icons',
    );
  }
  debPackageVersion(options.version);

  const workDir = join(dirname(debPath), '.linux-deb');
  const root = join(workDir, 'root');
  const installed = join(root, LINUX_INSTALL_DIR.slice(1));
  rmSync(workDir, { recursive: true, force: true });
  rmSync(debPath, { force: true });
  for (const dir of ['opt', 'usr/bin', 'usr/share/applications', 'usr/share/icons/hicolor/512x512/apps']) {
    mkdirSync(join(root, dir), { recursive: true });
  }

  renameSync(appPath, installed);
  try {
    symlinkSync(`${LINUX_INSTALL_DIR}/${LINUX_EXECUTABLE}`, join(root, DEB_LAUNCHER));
    writeFileSync(join(root, DEB_DESKTOP_FILE), desktopEntry());
    copyFileSync(options.iconPath, join(root, DEB_ICON_FILE));
    const installedSizeKiB = normalizeTree(root);
    const debian = join(root, 'DEBIAN');
    mkdirSync(debian);
    chmodSync(debian, 0o755);
    writeFileSync(join(debian, 'control'), debControl({ version: options.version, installedSizeKiB }));
    writeFileSync(join(debian, 'postinst'), postinstScript());
    writeFileSync(join(debian, 'postrm'), postrmScript());
    chmodSync(join(debian, 'control'), 0o644);
    chmodSync(join(debian, 'postinst'), 0o755);
    chmodSync(join(debian, 'postrm'), 0o755);
    execFileSync('dpkg-deb', ['--root-owner-group', '--build', root, debPath], { stdio: 'inherit' });
  } finally {
    renameSync(installed, appPath);
    rmSync(workDir, { recursive: true, force: true });
  }
  if (!existsSync(debPath) || statSync(debPath).size === 0) {
    throw new PayloadError(`dpkg-deb did not produce ${debPath}`, 'check the dpkg-deb output above');
  }
  return { debPath };
}

export interface DebEntry {
  mode: string;
  owner: string;
  size: number;
  path: string;
  linkTarget: string | null;
}

/** Skip `count` whitespace-separated fields; returns the rest of the line after the following whitespace. */
function afterFields(line: string, count: number): { fields: string[]; rest: string } | null {
  const fields: string[] = [];
  let i = 0;
  while (fields.length < count) {
    while (i < line.length && (line[i] === ' ' || line[i] === '\t')) i += 1;
    if (i >= line.length) return null;
    const start = i;
    while (i < line.length && line[i] !== ' ' && line[i] !== '\t') i += 1;
    fields.push(line.slice(start, i));
  }
  while (i < line.length && (line[i] === ' ' || line[i] === '\t')) i += 1;
  return i >= line.length ? null : { fields, rest: line.slice(i) };
}

/** Parse `dpkg-deb -c` (a `tar -tv` listing): mode, owner/group, size, date, time, path, and ` -> target` for links. */
export function parseDebContents(listing: string): DebEntry[] {
  const entries: DebEntry[] = [];
  for (const line of listing.split('\n')) {
    if (line.trim() === '') continue;
    const parsed = afterFields(line, 5);
    if (parsed === null) throw new Error(`Unrecognized dpkg-deb -c line: ${line}`);
    const [mode, owner, size] = parsed.fields as [string, string, string];
    let path = parsed.rest;
    let linkTarget: string | null = null;
    if (mode.startsWith('l')) {
      const arrow = path.indexOf(' -> ');
      if (arrow === -1) throw new Error(`Symlink without a target in dpkg-deb -c line: ${line}`);
      linkTarget = path.slice(arrow + ' -> '.length);
      path = path.slice(0, arrow);
    }
    entries.push({ mode, owner, size: Number(size), path, linkTarget });
  }
  return entries;
}

/** Files the package must ship, as `dpkg-deb -c` spells them. `release` adds the bundled agent and updater config. */
export function requiredDebPaths(release: boolean): string[] {
  const app = (rel: string): string => `${DEB_APP_ROOT}${rel}`;
  return [
    app(LINUX_EXECUTABLE),
    app('chrome-sandbox'),
    app('resources/app/package.json'),
    app(`resources/native/${LINUX_ADDON}`),
    ...LINUX_CUDA_HEADER_MARKERS.map((marker) => app(`resources/native/include/${marker}`)),
    app('resources/www/index.html'),
    app('resources/apparmor-profile'),
    ...(release
      ? [app('resources/native/mlx-agent'), app('resources/native/mlx-agent.tag'), app('resources/app-update.yml')]
      : []),
    DEB_DESKTOP_FILE,
    DEB_ICON_FILE,
  ];
}

const FIXED_DEB_FILES = new Set([DEB_LAUNCHER, DEB_DESKTOP_FILE, DEB_ICON_FILE]);

function isAncestorDirectory(path: string): boolean {
  if (!path.endsWith('/')) return false;
  return [DEB_APP_ROOT, ...FIXED_DEB_FILES].some((target) => target.startsWith(path) && target !== path);
}

/** What is wrong with a package listing, one message per problem. */
export function debContentProblems(entries: readonly DebEntry[], options: { release: boolean }): string[] {
  const problems: string[] = [];
  const byPath = new Map(entries.map((entry) => [entry.path, entry]));
  for (const path of requiredDebPaths(options.release)) {
    const entry = byPath.get(path);
    if (entry === undefined || !entry.mode.startsWith('-')) problems.push(`missing ${path}`);
    else if (entry.size === 0) problems.push(`empty ${path}`);
  }
  const launcher = byPath.get(DEB_LAUNCHER);
  const launcherTarget = `${LINUX_INSTALL_DIR}/${LINUX_EXECUTABLE}`;
  if (launcher === undefined || launcher.linkTarget !== launcherTarget) {
    problems.push(`${DEB_LAUNCHER} must be a symlink to ${launcherTarget}`);
  }
  for (const entry of entries) {
    if (entry.owner !== 'root/root') problems.push(`${entry.path} is owned by ${entry.owner}, not root/root`);
    const name = entry.path.endsWith('/') ? '' : entry.path.slice(entry.path.lastIndexOf('/') + 1);
    if (isBundledCudaRuntime(name)) problems.push(`bundles a CUDA library: ${entry.path}`);
    const allowed =
      entry.path === DEB_APP_ROOT ||
      entry.path.startsWith(DEB_APP_ROOT) ||
      FIXED_DEB_FILES.has(entry.path) ||
      (entry.mode.startsWith('d') && isAncestorDirectory(entry.path));
    if (!allowed) problems.push(`installs outside ${LINUX_INSTALL_DIR} and its launcher entries: ${entry.path}`);
  }
  return problems;
}

/** Parse `dpkg-deb -f <deb> <fields…>` output (`Field: value` lines). */
export function parseDebFields(text: string): Record<string, string> {
  const fields: Record<string, string> = {};
  for (const line of text.split('\n')) {
    const colon = line.indexOf(':');
    if (colon <= 0 || line.startsWith(' ')) continue;
    fields[line.slice(0, colon)] = line.slice(colon + 1).trim();
  }
  return fields;
}

/** Read the package back with dpkg-deb and fail unless its fields, maintainer scripts and file list are right. */
export function verifyLinuxDeb(options: { debPath: string; expectedVersion: string; release?: boolean }): void {
  requireDpkgDeb();
  const fields = parseDebFields(
    execFileSync('dpkg-deb', ['-f', options.debPath, 'Package', 'Version', 'Architecture'], { encoding: 'utf-8' }),
  );
  const expected = {
    Package: DEB_PACKAGE,
    Version: debPackageVersion(options.expectedVersion),
    Architecture: DEB_ARCHITECTURE,
  };
  for (const [field, value] of Object.entries(expected)) {
    if (fields[field] !== value) {
      throw new ReleaseVersionError(
        `${options.debPath} has ${field} ${JSON.stringify(fields[field] ?? '')}, expected ${JSON.stringify(value)}`,
        'rebuild the .deb with package-linux.ts --app-version <version>',
      );
    }
  }
  for (const script of ['postinst', 'postrm']) {
    const result = spawnSync('dpkg-deb', ['--info', options.debPath, script], { encoding: 'utf-8' });
    if (result.status !== 0 || (result.stdout ?? '').trim() === '') {
      throw new PayloadError(`${options.debPath} has no ${script} maintainer script`, 'rebuild with package-linux.ts');
    }
  }
  const listing = execFileSync('dpkg-deb', ['-c', options.debPath], {
    encoding: 'utf-8',
    maxBuffer: 256 * 1024 * 1024,
  });
  const problems = debContentProblems(parseDebContents(listing), { release: options.release === true });
  if (problems.length > 0) {
    throw new PayloadError(
      `${options.debPath} is not a valid Portato package:\n  ${problems.join('\n  ')}`,
      'repackage',
    );
  }
}
