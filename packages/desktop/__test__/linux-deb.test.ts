import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { LINUX_CUDA_HEADER_MARKERS } from '../../core/linux-cuda-include.js';
import {
  apparmorProfile,
  buildLinuxDeb,
  DEB_DEPENDS,
  debContentProblems,
  debControl,
  desktopEntry,
  parseDebContents,
  parseDebFields,
  postinstScript,
  postrmScript,
  requiredDebPaths,
  verifyLinuxDeb,
  type DebEntry,
} from '../scripts/linux-deb.js';
import { LINUX_ADDON } from '../scripts/linux-payload.js';

function hasCommand(command: string, args: string[]): boolean {
  const result = spawnSync(command, args, { stdio: 'ignore' });
  return result.error === undefined && result.status === 0;
}

const HAS_DPKG_DEB = hasCommand('dpkg-deb', ['--version']);
const HAS_SH = existsSync('/bin/sh');

/** A listing shaped like `dpkg-deb -c` of a good package. */
function listing(extra: string[] = [], options: { release?: boolean } = {}): string {
  const dir = (path: string): string => `drwxr-xr-x root/root         0 2026-11-29 12:00 ${path}`;
  const file = (path: string, mode = '-rw-r--r--'): string => `${mode} root/root      1234 2026-11-29 12:00 ${path}`;
  return [
    dir('./'),
    dir('./opt/'),
    dir('./opt/Portato/'),
    file('./opt/Portato/portato', '-rwxr-xr-x'),
    file('./opt/Portato/chrome-sandbox', '-rwxr-xr-x'),
    dir('./opt/Portato/resources/'),
    file('./opt/Portato/resources/app/package.json'),
    file(`./opt/Portato/resources/native/${LINUX_ADDON}`, '-rwxr-xr-x'),
    ...LINUX_CUDA_HEADER_MARKERS.map((marker) => file(`./opt/Portato/resources/native/include/${marker}`)),
    file('./opt/Portato/resources/www/index.html'),
    file('./opt/Portato/resources/apparmor-profile'),
    ...(options.release === true
      ? [
          file('./opt/Portato/resources/native/mlx-agent', '-rwxr-xr-x'),
          file('./opt/Portato/resources/native/mlx-agent.tag'),
          file('./opt/Portato/resources/app-update.yml'),
        ]
      : []),
    file('./opt/Portato/resources/app/node_modules/some pkg/file with spaces.js'),
    dir('./usr/'),
    dir('./usr/bin/'),
    'lrwxrwxrwx root/root         0 2026-11-29 12:00 ./usr/bin/portato -> /opt/Portato/portato',
    dir('./usr/share/'),
    dir('./usr/share/applications/'),
    file('./usr/share/applications/portato.desktop'),
    dir('./usr/share/icons/'),
    dir('./usr/share/icons/hicolor/'),
    dir('./usr/share/icons/hicolor/512x512/'),
    dir('./usr/share/icons/hicolor/512x512/apps/'),
    file('./usr/share/icons/hicolor/512x512/apps/portato.png'),
    ...extra,
    '',
  ].join('\n');
}

describe('debControl', () => {
  it('writes the Debian version, arm64, and the Electron plus BLAS/LAPACK dependencies', () => {
    const control = debControl({ version: '0.0.26-rc.1', installedSizeKiB: 812345 });
    const fields = parseDebFields(control);
    expect(fields).toMatchObject({
      Package: 'portato',
      Version: '0.0.26~rc.1',
      Architecture: 'arm64',
      'Installed-Size': '812345',
    });
    expect(fields.Depends).toBe(DEB_DEPENDS.join(', '));
    expect(fields.Depends).toContain('libgtk-3-0t64 | libgtk-3-0');
    expect(fields.Depends).toContain('libblas3 | libblas.so.3');
    expect(fields.Depends).toContain('liblapack3 | liblapack.so.3');
    expect(fields.Depends).not.toMatch(/cuda|cudnn|nvidia/i);
    expect(control.endsWith('\n')).toBe(true);
  });

  it('refuses a version dpkg would split into a Debian revision', () => {
    expect(() => debControl({ version: '0.0.26-rc-1', installedSizeKiB: 1 })).toThrow(/hyphen/);
  });
});

describe('desktop entry and AppArmor profile', () => {
  it('launches the installed executable and names the installed icon', () => {
    const entry = desktopEntry();
    expect(entry.startsWith('[Desktop Entry]\n')).toBe(true);
    expect(entry).toContain('Exec=/opt/Portato/portato %U\n');
    expect(entry).toContain('Icon=portato\n');
    expect(entry).not.toContain('--no-sandbox');
  });

  it('grants user namespaces to the installed executable only', () => {
    const profile = apparmorProfile();
    expect(profile).toContain('abi <abi/4.0>,');
    expect(profile).toContain('profile "portato" "/opt/Portato/portato" flags=(unconfined) {');
    expect(profile).toContain('  userns,');
  });
});

describe('maintainer scripts', () => {
  it('sets chrome-sandbox setuid only without user namespaces and installs the profile through apparmor_parser', () => {
    const postinst = postinstScript();
    expect(postinst.startsWith('#!/bin/sh\nset -e\n')).toBe(true);
    expect(postinst).toContain("chmod 4755 '/opt/Portato/chrome-sandbox'");
    expect(postinst).toContain("chmod 0755 '/opt/Portato/chrome-sandbox'");
    expect(postinst).toContain("cp -f '/opt/Portato/resources/apparmor-profile' '/etc/apparmor.d/portato'");
    expect(postinst).toContain('apparmor_parser --replace --write-cache --skip-read-cache');
    expect(postinst).not.toContain('--no-sandbox');
  });

  it('removes the profile on remove and purge, not on upgrade', () => {
    const postrm = postrmScript();
    expect(postrm).toContain('  remove|purge)\n');
    expect(postrm).not.toContain('upgrade');
    expect(postrm).toContain("rm -f '/etc/apparmor.d/portato'");
  });

  it.skipIf(!HAS_SH).each([
    ['postinst', postinstScript],
    ['postrm', postrmScript],
  ])('%s parses as POSIX sh', (name, script) => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-deb-script-'));
    try {
      writeFileSync(join(dir, name), script());
      const result = spawnSync('/bin/sh', ['-n', join(dir, name)], { encoding: 'utf-8' });
      expect(result.stderr).toBe('');
      expect(result.status).toBe(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('parseDebContents', () => {
  it('reads mode, owner, size, path with spaces, and symlink targets', () => {
    const entries = parseDebContents(listing());
    expect(entries.find((entry) => entry.path === './usr/bin/portato')).toEqual({
      mode: 'lrwxrwxrwx',
      owner: 'root/root',
      size: 0,
      path: './usr/bin/portato',
      linkTarget: '/opt/Portato/portato',
    });
    expect(entries.map((entry) => entry.path)).toContain(
      './opt/Portato/resources/app/node_modules/some pkg/file with spaces.js',
    );
    expect(entries.find((entry) => entry.path === './opt/Portato/portato')?.size).toBe(1234);
  });

  it('refuses a line it cannot read', () => {
    expect(() => parseDebContents('-rw-r--r-- root/root 12')).toThrow(/Unrecognized/);
    expect(() => parseDebContents('lrwxrwxrwx root/root 0 2026-11-29 12:00 ./usr/bin/portato')).toThrow(/target/);
  });
});

describe('debContentProblems', () => {
  it.each([false, true])('accepts a good package (release %s)', (release) => {
    expect(debContentProblems(parseDebContents(listing([], { release })), { release })).toEqual([]);
  });

  it('requires the agent and the updater config only in a release package', () => {
    const problems = debContentProblems(parseDebContents(listing()), { release: true });
    expect(problems).toEqual([
      'missing ./opt/Portato/resources/native/mlx-agent',
      'missing ./opt/Portato/resources/native/mlx-agent.tag',
      'missing ./opt/Portato/resources/app-update.yml',
    ]);
    expect(requiredDebPaths(false)).not.toContain('./opt/Portato/resources/app-update.yml');
  });

  it('names a missing header marker and an empty addon', () => {
    const entries = parseDebContents(listing())
      .filter((entry) => !entry.path.endsWith('cute/tensor.hpp'))
      .map((entry): DebEntry => (entry.path.endsWith(LINUX_ADDON) ? { ...entry, size: 0 } : entry));
    expect(debContentProblems(entries, { release: false })).toEqual([
      `empty ./opt/Portato/resources/native/${LINUX_ADDON}`,
      'missing ./opt/Portato/resources/native/include/cute/tensor.hpp',
    ]);
  });

  it('refuses files not owned by root', () => {
    const problems = debContentProblems(
      parseDebContents(listing(['-rw-r--r-- runner/docker 5 2026-11-29 12:00 ./opt/Portato/LICENSE'])),
      { release: false },
    );
    expect(problems).toEqual(['./opt/Portato/LICENSE is owned by runner/docker, not root/root']);
  });

  it('refuses a bundled CUDA library', () => {
    const problems = debContentProblems(
      parseDebContents(
        listing(['-rw-r--r-- root/root 5 2026-11-29 12:00 ./opt/Portato/resources/native/libcudart.so.13']),
      ),
      { release: false },
    );
    expect(problems).toEqual(['bundles a CUDA library: ./opt/Portato/resources/native/libcudart.so.13']);
  });

  it('refuses files installed anywhere else', () => {
    const problems = debContentProblems(
      parseDebContents(
        listing([
          'drwxr-xr-x root/root 0 2026-11-29 12:00 ./etc/',
          '-rw-r--r-- root/root 5 2026-11-29 12:00 ./etc/apparmor.d/portato',
          '-rw-r--r-- root/root 5 2026-11-29 12:00 ./usr/bin/other',
        ]),
      ),
      { release: false },
    );
    expect(problems).toEqual([
      'installs outside /opt/Portato and its launcher entries: ./etc/',
      'installs outside /opt/Portato and its launcher entries: ./etc/apparmor.d/portato',
      'installs outside /opt/Portato and its launcher entries: ./usr/bin/other',
    ]);
  });

  it('requires the launcher symlink to point at the installed executable', () => {
    const entries = parseDebContents(listing()).map((entry): DebEntry =>
      entry.path === './usr/bin/portato' ? { ...entry, linkTarget: 'portato' } : entry,
    );
    expect(debContentProblems(entries, { release: false })).toEqual([
      './usr/bin/portato must be a symlink to /opt/Portato/portato',
    ]);
  });
});

describe.skipIf(!HAS_DPKG_DEB)('buildLinuxDeb with dpkg-deb', () => {
  function write(root: string, rel: string, content = rel): void {
    mkdirSync(dirname(join(root, rel)), { recursive: true });
    writeFileSync(join(root, rel), content);
  }

  it('builds a package verifyLinuxDeb accepts and leaves the app where it was', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-linux-deb-'));
    try {
      const app = join(root, 'Portato-linux-arm64');
      write(app, 'portato', '#!/bin/sh\n');
      write(app, 'chrome-sandbox');
      write(app, 'resources/app/package.json', '{"version":"0.0.26"}');
      write(app, `resources/native/${LINUX_ADDON}`);
      for (const marker of LINUX_CUDA_HEADER_MARKERS) write(app, `resources/native/include/${marker}`);
      write(app, 'resources/www/index.html');
      write(app, 'resources/apparmor-profile', apparmorProfile());
      write(root, 'icon.png', 'png');

      const debPath = join(root, 'Portato-0.0.26-linux-arm64.deb');
      buildLinuxDeb({ appPath: app, debPath, version: '0.0.26', iconPath: join(root, 'icon.png') });

      expect(() => verifyLinuxDeb({ debPath, expectedVersion: '0.0.26' })).not.toThrow();
      expect(() => verifyLinuxDeb({ debPath, expectedVersion: '0.0.27' })).toThrow(/Version/);
      expect(existsSync(join(app, 'portato'))).toBe(true);
      expect(readdirSync(root).sort()).toEqual(['Portato-0.0.26-linux-arm64.deb', 'Portato-linux-arm64', 'icon.png']);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
