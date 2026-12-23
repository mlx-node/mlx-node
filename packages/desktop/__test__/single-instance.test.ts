import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  classifyInstanceActivity,
  classifyLockLoss,
  classifyResolvedHandoffTarget,
  classifySecondInstance,
  compareVersions,
  detectLegacyRunningVersion,
  formatLockLossWarning,
  formatStagedUpdateNotice,
  formatVersionHandoffPrompt,
  HANDOFF_VALIDATE_TIMEOUT_MS,
  INSTANCE_OWNER_PREFIX,
  INSTANCE_OWNER_SUFFIX,
  instanceOwnerPath,
  isPidAlive,
  isSameHandoffTarget,
  MAX_MANIFEST_BYTES,
  parseSemver,
  parseSingleInstancePayload,
  readLiveInstanceOwner,
  removeInstanceOwnerFile,
  resolveHandoffTarget,
  resolveHandoffTargetAsync,
  shouldInspectSecondInstance,
  SINGLE_INSTANCE_PROTOCOL,
  withHandoffTimeout,
  writeInstanceOwner,
  type HandoffTarget,
  type InstanceOwnerRecord,
  type SingleInstancePayload,
} from '../src/main/single-instance.js';

describe('parseSemver and compareVersions', () => {
  it('compares core numeric triples accurately', () => {
    expect(compareVersions('0.0.26', '0.0.27')).toBe(-1);
    expect(compareVersions('0.0.27', '0.0.26')).toBe(1);
    expect(compareVersions('0.0.27', '0.0.27')).toBe(0);
    expect(compareVersions('0.9.0', '0.10.0')).toBe(-1);
    expect(compareVersions('1.0.0', '0.99.99')).toBe(1);
  });

  it('handles prerelease precedence and ignores build metadata', () => {
    expect(compareVersions('0.0.27-rc.1', '0.0.27')).toBe(-1);
    expect(compareVersions('0.0.27', '0.0.27-rc.1')).toBe(1);
    expect(compareVersions('0.0.27-rc.2', '0.0.27-rc.10')).toBe(-1);
    expect(compareVersions('0.0.27-rc.10', '0.0.27-rc.2')).toBe(1);
    expect(compareVersions('1.0.0-1', '1.0.0-alpha')).toBe(-1);
    expect(compareVersions('1.0.0-alpha', '1.0.0-beta')).toBe(-1);
    expect(compareVersions('1.0.0-alpha', '1.0.0-alpha.1')).toBe(-1);
    expect(compareVersions('1.0.0-0a', '1.0.0-0b')).toBe(-1);
    expect(compareVersions('0.0.27+build.1', '0.0.27+build.2')).toBe(0);
    expect(compareVersions('0.0.27+001', '0.0.27')).toBe(0);
  });

  it('fails closed (returns null) for invalid semver strings', () => {
    for (const bad of ['', 'nightly', 'v0.0.27', '0.01.0', '1.2', '1.2.3.4', '1.0.0-01', '1.0.0-', '1.0.0+']) {
      expect(parseSemver(bad), bad).toBeNull();
      expect(compareVersions(bad, '0.0.27'), bad).toBeNull();
      expect(compareVersions('0.0.27', bad), bad).toBeNull();
    }
  });
});

describe('parseSingleInstancePayload', () => {
  const valid: SingleInstancePayload = {
    protocol: SINGLE_INSTANCE_PROTOCOL,
    version: '0.0.28',
    execPath: 'C:\\Program Files\\Portato\\Portato.exe',
    pid: 4242,
    windowsStore: false,
  };

  it('parses valid payloads with and without smoke', () => {
    expect(parseSingleInstancePayload(valid)).toEqual(valid);
    expect(parseSingleInstancePayload({ ...valid, smoke: true })).toEqual({ ...valid, smoke: true });
  });

  it('rejects absent, legacy empty, or malformed payloads', () => {
    expect(parseSingleInstancePayload(undefined)).toBeNull();
    expect(parseSingleInstancePayload(null)).toBeNull();
    expect(parseSingleInstancePayload({})).toBeNull();
    expect(parseSingleInstancePayload([])).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, protocol: 2 })).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, version: '' })).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, execPath: '' })).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, pid: 0 })).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, pid: -5 })).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, pid: 1.5 })).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, windowsStore: 'false' })).toBeNull();
    expect(parseSingleInstancePayload({ ...valid, smoke: 1 })).toBeNull();
  });
});

describe('instance owner file persistence and PID checks', () => {
  let root: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-single-instance-'));
  });

  afterEach(() => {
    rmSync(root, { recursive: true, force: true });
  });

  const record: InstanceOwnerRecord = {
    protocol: SINGLE_INSTANCE_PROTOCOL,
    version: '0.0.27',
    execPath: 'C:\\Users\\me\\AppData\\Local\\Programs\\Portato\\Portato.exe',
    pid: 12345,
    windowsStore: false,
    startedAt: 1_700_000_000_000,
  };

  it('writes uniquely named per-owner files so removing an older owner never deletes a successor', () => {
    const userData = join(root, 'mlx-node');
    expect(readLiveInstanceOwner(userData, 99999)).toBeNull();
    expect(instanceOwnerPath(userData, record.pid, record.startedAt)).toBe(
      join(userData, `${INSTANCE_OWNER_PREFIX}${record.pid}-${record.startedAt}${INSTANCE_OWNER_SUFFIX}`),
    );

    const oldFile = writeInstanceOwner(userData, record, { isPidAlive: (pid) => pid === record.pid });
    expect(oldFile).toBe(instanceOwnerPath(userData, record.pid, record.startedAt));
    expect(readLiveInstanceOwner(userData, 99999, { isPidAlive: (pid) => pid === record.pid })).toEqual(record);
    // Excludes self PID.
    expect(readLiveInstanceOwner(userData, record.pid, { isPidAlive: (pid) => pid === record.pid })).toBeNull();

    const successor: InstanceOwnerRecord = {
      ...record,
      version: '0.0.28',
      pid: 23456,
      startedAt: record.startedAt + 500,
    };
    const bothAlive = new Set([record.pid, successor.pid]);
    const newFile = writeInstanceOwner(userData, successor, { isPidAlive: (pid) => bothAlive.has(pid) });
    expect(newFile).not.toBe(oldFile);
    // Both live -> returns the newest startedAt.
    expect(readLiveInstanceOwner(userData, 99999, { isPidAlive: (pid) => bothAlive.has(pid) })).toEqual(successor);

    // Late exit of older owner unlinks ONLY its own per-owner file and leaves successor untouched.
    removeInstanceOwnerFile(oldFile);
    expect(existsSync(oldFile)).toBe(false);
    expect(existsSync(newFile)).toBe(true);
    expect(readLiveInstanceOwner(userData, 99999, { isPidAlive: (pid) => pid === successor.pid })).toEqual(successor);

    // Removing successor's file cleans it up and repeated removals are safe no-ops.
    removeInstanceOwnerFile(newFile);
    expect(existsSync(newFile)).toBe(false);
    expect(readLiveInstanceOwner(userData, 99999, { isPidAlive: () => true })).toBeNull();
    expect(() => removeInstanceOwnerFile(newFile)).not.toThrow();
  });

  it('sweeps dead stale per-owner files on write while preserving live owners and unrelated files', () => {
    const userData = join(root, 'sweep');
    mkdirSync(userData, { recursive: true });

    const staleDeadPath = instanceOwnerPath(userData, 11111, 1_600_000_000_000);
    writeFileSync(staleDeadPath, JSON.stringify({ ...record, pid: 11111, startedAt: 1_600_000_000_000 }), 'utf8');
    const corruptDeadPath = instanceOwnerPath(userData, 11112, 1_600_000_000_100);
    writeFileSync(corruptDeadPath, '{truncated', 'utf8');
    const otherLivePath = instanceOwnerPath(userData, 22222, 1_650_000_000_000);
    writeFileSync(otherLivePath, JSON.stringify({ ...record, pid: 22222, startedAt: 1_650_000_000_000 }), 'utf8');
    const unrelatedPath = join(userData, 'settings.json');
    writeFileSync(unrelatedPath, '{}', 'utf8');

    const livePids = new Set([22222, record.pid]);
    const written = writeInstanceOwner(userData, record, { isPidAlive: (pid) => livePids.has(pid) });

    expect(existsSync(staleDeadPath)).toBe(false);
    expect(existsSync(corruptDeadPath)).toBe(false);
    expect(existsSync(otherLivePath)).toBe(true);
    expect(existsSync(written)).toBe(true);
    expect(existsSync(unrelatedPath)).toBe(true);
  });

  it('ignores corrupt, schema-invalid, or dead-PID owner files when reading live owner', () => {
    const userData = join(root, 'corrupt');
    mkdirSync(userData, { recursive: true });

    writeFileSync(instanceOwnerPath(userData, 1001, 1000), '{not-json', 'utf8');
    writeFileSync(
      instanceOwnerPath(userData, 1002, 2000),
      JSON.stringify({ ...record, pid: 1002, protocol: 99 }),
      'utf8',
    );
    writeFileSync(
      instanceOwnerPath(userData, 1003, 3000),
      JSON.stringify({ ...record, pid: 1003, startedAt: -1 }),
      'utf8',
    );
    writeFileSync(
      instanceOwnerPath(userData, 1004, 4000),
      JSON.stringify({ ...record, pid: 1004, startedAt: 4000 }),
      'utf8',
    );
    writeFileSync(join(userData, 'instance.json'), JSON.stringify(record), 'utf8');

    // Only PID 1004 is valid, and if it is dead -> null.
    expect(readLiveInstanceOwner(userData, 99999, { isPidAlive: () => false })).toBeNull();
    // If PID 1004 is alive -> returns PID 1004 while ignoring invalid files.
    expect(readLiveInstanceOwner(userData, 99999, { isPidAlive: (pid) => pid === 1004 })?.pid).toBe(1004);
  });

  it('reports current process PID as alive and rejects invalid PIDs', () => {
    expect(isPidAlive(process.pid)).toBe(true);
    expect(isPidAlive(0)).toBe(false);
    expect(isPidAlive(-1)).toBe(false);
    expect(isPidAlive(Number.NaN)).toBe(false);
    expect(isPidAlive(1.5)).toBe(false);
  });
});

describe('resolveHandoffTarget and resolveHandoffTargetAsync', () => {
  let root: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-handoff-exe-'));
  });

  afterEach(() => {
    rmSync(root, { recursive: true, force: true });
  });

  function write(rel: string, contents: string): string {
    const full = join(root, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, contents, 'utf8');
    return full;
  }

  function expectedTarget(exePath: string, version: string): HandoffTarget {
    const canonical = realpathSync(exePath);
    const s = statSync(canonical);
    return { execPath: canonical, version, size: s.size, mtimeMs: s.mtimeMs };
  }

  it('resolves canonical path, on-disk semver version, and file identity for valid win32, darwin, and linux executables (sync and async)', async () => {
    const winExe = write('win/Portato.exe', 'pe');
    write('win/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }));
    const winExpected = expectedTarget(winExe, '0.0.28');
    expect(resolveHandoffTarget(winExe, { platform: 'win32', currentWindowsStore: false })).toEqual(winExpected);
    expect(await resolveHandoffTargetAsync(winExe, { platform: 'win32', currentWindowsStore: false })).toEqual(
      winExpected,
    );

    const winLowerExe = write('win-lower/portato.exe', 'pe');
    write(
      'win-lower/resources/app/package.json',
      JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.29-rc.1' }),
    );
    const winLowerExpected = expectedTarget(winLowerExe, '0.0.29-rc.1');
    expect(resolveHandoffTarget(winLowerExe, { platform: 'win32', currentWindowsStore: false })).toEqual(
      winLowerExpected,
    );
    expect(await resolveHandoffTargetAsync(winLowerExe, { platform: 'win32', currentWindowsStore: false })).toEqual(
      winLowerExpected,
    );

    const macExe = write('Portato.app/Contents/MacOS/Portato', 'mach-o');
    write(
      'Portato.app/Contents/Resources/app/package.json',
      JSON.stringify({ name: '@mlx-node/desktop', version: '0.1.0' }),
    );
    const macExpected = expectedTarget(macExe, '0.1.0');
    expect(resolveHandoffTarget(macExe, { platform: 'darwin', currentWindowsStore: false })).toEqual(macExpected);
    expect(await resolveHandoffTargetAsync(macExe, { platform: 'darwin', currentWindowsStore: false })).toEqual(
      macExpected,
    );

    const linuxLower = write('linux-lower/portato', 'elf');
    write('linux-lower/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }));
    const linuxLowerExpected = expectedTarget(linuxLower, '0.0.28');
    expect(resolveHandoffTarget(linuxLower, { platform: 'linux', currentWindowsStore: false })).toEqual(
      linuxLowerExpected,
    );
    expect(await resolveHandoffTargetAsync(linuxLower, { platform: 'linux', currentWindowsStore: false })).toEqual(
      linuxLowerExpected,
    );

    const linuxCap = write('linux-cap/Portato', 'elf');
    write('linux-cap/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.30' }));
    const linuxCapExpected = expectedTarget(linuxCap, '0.0.30');
    expect(resolveHandoffTarget(linuxCap, { platform: 'linux', currentWindowsStore: false })).toEqual(linuxCapExpected);
    expect(await resolveHandoffTargetAsync(linuxCap, { platform: 'linux', currentWindowsStore: false })).toEqual(
      linuxCapExpected,
    );
  });

  it('enforces the 64 KiB manifest cap in both sync and async resolvers', async () => {
    expect(MAX_MANIFEST_BYTES).toBe(64 * 1024);

    const exactExe = write('exact/Portato.exe', 'pe');
    const prefix = '{"name":"@mlx-node/desktop","version":"0.0.28","pad":"';
    const suffix = '"}';
    const exactManifest = `${prefix}${'a'.repeat(MAX_MANIFEST_BYTES - prefix.length - suffix.length)}${suffix}`;
    expect(Buffer.byteLength(exactManifest, 'utf8')).toBe(MAX_MANIFEST_BYTES);
    write('exact/resources/app/package.json', exactManifest);
    const exactExpected = expectedTarget(exactExe, '0.0.28');
    expect(resolveHandoffTarget(exactExe, { platform: 'win32', currentWindowsStore: false })).toEqual(exactExpected);
    expect(await resolveHandoffTargetAsync(exactExe, { platform: 'win32', currentWindowsStore: false })).toEqual(
      exactExpected,
    );

    const oversizedExe = write('oversized/Portato.exe', 'pe');
    const oversizedManifest = `${prefix}${'a'.repeat(MAX_MANIFEST_BYTES - prefix.length - suffix.length + 1)}${suffix}`;
    expect(Buffer.byteLength(oversizedManifest, 'utf8')).toBe(MAX_MANIFEST_BYTES + 1);
    write('oversized/resources/app/package.json', oversizedManifest);
    expect(resolveHandoffTarget(oversizedExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(await resolveHandoffTargetAsync(oversizedExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();
  });

  it('detects executable size, mtime, or manifest version mutation via isSameHandoffTarget', async () => {
    const exe = write('mutate/Portato.exe', 'pe-v1');
    const manifestFile = write(
      'mutate/resources/app/package.json',
      JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }),
    );
    const initial = await resolveHandoffTargetAsync(exe, { platform: 'win32', currentWindowsStore: false });
    expect(initial).not.toBeNull();
    expect(isSameHandoffTarget(initial!, { ...initial! })).toBe(true);

    // Pure field mutation checks.
    expect(isSameHandoffTarget(initial!, { ...initial!, execPath: `${initial!.execPath}.other` })).toBe(false);
    expect(isSameHandoffTarget(initial!, { ...initial!, version: '0.0.29' })).toBe(false);
    expect(isSameHandoffTarget(initial!, { ...initial!, size: initial!.size + 1 })).toBe(false);
    expect(isSameHandoffTarget(initial!, { ...initial!, mtimeMs: initial!.mtimeMs + 1000 })).toBe(false);

    // On-disk version mutation (even to another newer version) is rejected.
    writeFileSync(manifestFile, JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.29' }), 'utf8');
    const bumpedVersion = await resolveHandoffTargetAsync(exe, { platform: 'win32', currentWindowsStore: false });
    expect(bumpedVersion).not.toBeNull();
    expect(isSameHandoffTarget(bumpedVersion!, initial!)).toBe(false);

    // Restore manifest, mutate executable size on disk -> rejected.
    writeFileSync(manifestFile, JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }), 'utf8');
    writeFileSync(exe, 'pe-v1-replaced-longer', 'utf8');
    const mutatedSize = resolveHandoffTarget(exe, { platform: 'win32', currentWindowsStore: false });
    expect(mutatedSize).not.toBeNull();
    expect(isSameHandoffTarget(mutatedSize!, initial!)).toBe(false);

    // Same size, mutated mtime -> rejected.
    const beforeMtime = resolveHandoffTarget(exe, { platform: 'win32', currentWindowsStore: false })!;
    const bumpedTime = new Date(beforeMtime.mtimeMs + 5_000);
    utimesSync(exe, bumpedTime, bumpedTime);
    const afterMtime = resolveHandoffTarget(exe, { platform: 'win32', currentWindowsStore: false })!;
    expect(isSameHandoffTarget(afterMtime, beforeMtime)).toBe(false);
  });

  it('canonicalizes symlinks and rejects symlinks targeting unrelated binaries or WindowsApps', async () => {
    const realWinExe = write('real-app/Portato.exe', 'pe');
    write('real-app/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }));
    const aliasDir = join(root, 'alias');
    mkdirSync(aliasDir, { recursive: true });
    const validLink = join(aliasDir, 'Portato.exe');

    const evilTarget = write('evil/cmd.exe', 'pe');
    const evilDir = join(root, 'evil-link');
    mkdirSync(join(evilDir, 'resources', 'app'), { recursive: true });
    writeFileSync(
      join(evilDir, 'resources', 'app', 'package.json'),
      JSON.stringify({ name: '@mlx-node/desktop', version: '9.9.9' }),
      'utf8',
    );
    const evilLink = join(evilDir, 'Portato.exe');

    const storeTarget = write('Program Files/WindowsApps/Portato_1.0.28.0/Portato.exe', 'pe');
    write(
      'Program Files/WindowsApps/Portato_1.0.28.0/resources/app/package.json',
      JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }),
    );
    const storeLinkDir = join(root, 'store-link');
    mkdirSync(storeLinkDir, { recursive: true });
    const storeLink = join(storeLinkDir, 'Portato.exe');

    try {
      symlinkSync(realWinExe, validLink);
      symlinkSync(evilTarget, evilLink);
      symlinkSync(storeTarget, storeLink);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'EPERM') return;
      throw error;
    }

    const expected = expectedTarget(realWinExe, '0.0.28');
    expect(resolveHandoffTarget(validLink, { platform: 'win32', currentWindowsStore: false })).toEqual(expected);
    expect(await resolveHandoffTargetAsync(validLink, { platform: 'win32', currentWindowsStore: false })).toEqual(
      expected,
    );
    expect(resolveHandoffTarget(evilLink, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(await resolveHandoffTargetAsync(evilLink, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(resolveHandoffTarget(storeLink, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(await resolveHandoffTargetAsync(storeLink, { platform: 'win32', currentWindowsStore: false })).toBeNull();
  });

  it('rejects wrong package name, missing/invalid manifest version, wrong exe name, relative paths, WindowsApps, and Store current', async () => {
    const wrongPkgExe = write('wrong-pkg/Portato.exe', 'pe');
    write('wrong-pkg/resources/app/package.json', JSON.stringify({ name: 'other-app', version: '0.0.28' }));
    expect(resolveHandoffTarget(wrongPkgExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(await resolveHandoffTargetAsync(wrongPkgExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();

    const missingVersionExe = write('no-ver/Portato.exe', 'pe');
    write('no-ver/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop' }));
    expect(resolveHandoffTarget(missingVersionExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(
      await resolveHandoffTargetAsync(missingVersionExe, { platform: 'win32', currentWindowsStore: false }),
    ).toBeNull();

    const badVersionExe = write('bad-ver/Portato.exe', 'pe');
    write('bad-ver/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop', version: 'nightly' }));
    expect(resolveHandoffTarget(badVersionExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(
      await resolveHandoffTargetAsync(badVersionExe, { platform: 'win32', currentWindowsStore: false }),
    ).toBeNull();

    const missingManifestExe = write('no-manifest/Portato.exe', 'pe');
    expect(resolveHandoffTarget(missingManifestExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(
      await resolveHandoffTargetAsync(missingManifestExe, { platform: 'win32', currentWindowsStore: false }),
    ).toBeNull();

    const wrongExeName = write('wrong-name/mlx-node.exe', 'pe');
    write('wrong-name/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }));
    expect(resolveHandoffTarget(wrongExeName, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(await resolveHandoffTargetAsync(wrongExeName, { platform: 'win32', currentWindowsStore: false })).toBeNull();

    const storeExe = write('Program Files/WindowsApps/Portato_1.0.28.0/Portato.exe', 'pe');
    write(
      'Program Files/WindowsApps/Portato_1.0.28.0/resources/app/package.json',
      JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }),
    );
    expect(resolveHandoffTarget(storeExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(await resolveHandoffTargetAsync(storeExe, { platform: 'win32', currentWindowsStore: false })).toBeNull();

    const validWinExe = write('valid/Portato.exe', 'pe');
    write('valid/resources/app/package.json', JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }));
    expect(resolveHandoffTarget(validWinExe, { platform: 'win32', currentWindowsStore: true })).toBeNull();
    expect(await resolveHandoffTargetAsync(validWinExe, { platform: 'win32', currentWindowsStore: true })).toBeNull();

    expect(resolveHandoffTarget('relative/Portato.exe', { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(
      await resolveHandoffTargetAsync('relative/Portato.exe', { platform: 'win32', currentWindowsStore: false }),
    ).toBeNull();
    expect(
      resolveHandoffTarget(join(root, 'missing', 'Portato.exe'), { platform: 'win32', currentWindowsStore: false }),
    ).toBeNull();
    expect(resolveHandoffTarget(root, { platform: 'win32', currentWindowsStore: false })).toBeNull();
    expect(resolveHandoffTarget(`${validWinExe}\0`, { platform: 'win32', currentWindowsStore: false })).toBeNull();
  });
});

describe('withHandoffTimeout and shouldInspectSecondInstance', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('resolves before deadline, collapses hung promises to fallback at deadline, and swallows late rejections', async () => {
    expect(HANDOFF_VALIDATE_TIMEOUT_MS).toBe(1_500);
    vi.useFakeTimers();

    await expect(withHandoffTimeout(Promise.resolve('ok'), 100, null)).resolves.toBe('ok');
    expect(vi.getTimerCount()).toBe(0);

    const hung = Promise.withResolvers<string | null>();
    const timedOut = withHandoffTimeout(hung.promise, 100, null);
    await vi.advanceTimersByTimeAsync(100);
    await expect(timedOut).resolves.toBeNull();
    expect(vi.getTimerCount()).toBe(0);
    // Late rejection after timeout must not escape as unhandled rejection.
    hung.reject(new Error('late fs failure'));
    await vi.advanceTimersByTimeAsync(0);

    await expect(withHandoffTimeout(Promise.reject(new Error('boom')), 100, null)).resolves.toBeNull();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('fast-paths normal double-clicks (same execPath), smoke, unpackaged, store, and invalid payloads with zero I/O', () => {
    const current = {
      execPath: 'C:\\Portato-0.0.27\\Portato.exe',
      packaged: true,
      windowsStore: false,
    };
    const payload: SingleInstancePayload = {
      protocol: SINGLE_INSTANCE_PROTOCOL,
      version: '0.0.28',
      execPath: 'C:\\Portato-0.0.28\\Portato.exe',
      pid: 5555,
      windowsStore: false,
    };

    expect(shouldInspectSecondInstance(current, payload)).toEqual({ execPath: payload.execPath });
    expect(shouldInspectSecondInstance(current, { ...payload, execPath: current.execPath })).toBeNull();
    expect(shouldInspectSecondInstance(current, undefined)).toBeNull();
    expect(shouldInspectSecondInstance(current, {})).toBeNull();
    expect(shouldInspectSecondInstance(current, { ...payload, smoke: true })).toBeNull();
    expect(shouldInspectSecondInstance({ ...current, packaged: false }, payload)).toBeNull();
    expect(shouldInspectSecondInstance({ ...current, windowsStore: true }, payload)).toBeNull();
    expect(shouldInspectSecondInstance(current, { ...payload, windowsStore: true })).toBeNull();
  });

  it('classifies resolved targets strictly by verified semver precedence', () => {
    const baseTarget: HandoffTarget = {
      execPath: 'C:\\Portato-0.0.28\\Portato.exe',
      version: '0.0.28',
      size: 128,
      mtimeMs: 1_700_000_000_000,
    };
    expect(classifyResolvedHandoffTarget('0.0.27', baseTarget)).toEqual(baseTarget);
    expect(classifyResolvedHandoffTarget('0.0.28', baseTarget)).toBeNull();
    expect(classifyResolvedHandoffTarget('0.0.29', baseTarget)).toBeNull();
    expect(classifyResolvedHandoffTarget('0.0.27', { ...baseTarget, version: 'dev' })).toBeNull();
    expect(classifyResolvedHandoffTarget('0.0.27', null)).toBeNull();
  });
});

describe('classifySecondInstance', () => {
  const current = {
    version: '0.0.27',
    execPath: 'C:\\Portato-0.0.27\\Portato.exe',
    packaged: true,
    windowsStore: false,
    platform: 'win32' as const,
  };

  const incomingNewer: SingleInstancePayload = {
    protocol: SINGLE_INSTANCE_PROTOCOL,
    version: '0.0.28',
    execPath: 'C:\\Portato-0.0.28\\Portato.exe',
    pid: 5555,
    windowsStore: false,
  };

  it('hands off using canonical target path and on-disk manifest version rather than sender-supplied version', () => {
    const canonicalPath = 'C:\\Canonical\\Portato-0.0.28\\Portato.exe';
    const meta = { size: 4096, mtimeMs: 1_700_000_000_000 };

    // Spoofed higher sender version ('9.9.9') is ignored: verified on-disk version ('0.0.28') and canonical path win.
    expect(
      classifySecondInstance(
        current,
        { ...incomingNewer, version: '9.9.9' },
        {
          resolveTarget: (p) =>
            p === incomingNewer.execPath ? { execPath: canonicalPath, version: '0.0.28', ...meta } : null,
        },
      ),
    ).toEqual({
      action: 'handoff',
      execPath: canonicalPath,
      version: '0.0.28',
      ...meta,
    });

    // Spoofed higher sender version ('9.9.9') when on-disk manifest is same/older -> refuses handoff (activate).
    expect(
      classifySecondInstance(
        current,
        { ...incomingNewer, version: '9.9.9' },
        {
          resolveTarget: () => ({ execPath: canonicalPath, version: '0.0.27', ...meta }),
        },
      ),
    ).toEqual({ action: 'activate' });

    expect(
      classifySecondInstance(
        current,
        { ...incomingNewer, version: '9.9.9' },
        {
          resolveTarget: () => ({ execPath: canonicalPath, version: '0.0.26', ...meta }),
        },
      ),
    ).toEqual({ action: 'activate' });
  });

  it('skips target resolution completely on same-execPath normal double-click', () => {
    const resolveTarget = vi.fn();
    expect(
      classifySecondInstance(current, { ...incomingNewer, execPath: current.execPath }, { resolveTarget }),
    ).toEqual({ action: 'activate' });
    expect(resolveTarget).not.toHaveBeenCalled();
  });

  it('activates instead of handing off on same/older/invalid version, missing data, smoke, unpackaged, store, or unresolved target', () => {
    const resolveAs = (version: string) => ({
      resolveTarget: (execPath: string) => ({ execPath, version, size: 1024, mtimeMs: 1_700_000_000_000 }),
    });

    // Same on-disk version -> activate
    expect(classifySecondInstance(current, incomingNewer, resolveAs('0.0.27'))).toEqual({
      action: 'activate',
    });

    // Older on-disk version -> never downgrade
    expect(classifySecondInstance(current, incomingNewer, resolveAs('0.0.26'))).toEqual({
      action: 'activate',
    });

    // Unparseable on-disk version -> fail closed
    expect(classifySecondInstance(current, incomingNewer, resolveAs('dev'))).toEqual({
      action: 'activate',
    });

    // Missing/empty additionalData (pre-fix 0.0.24 launched while 0.0.27 runs) -> activate
    expect(classifySecondInstance(current, undefined, resolveAs('0.0.28'))).toEqual({ action: 'activate' });
    expect(classifySecondInstance(current, {}, resolveAs('0.0.28'))).toEqual({ action: 'activate' });

    // Smoke run -> activate
    expect(classifySecondInstance(current, { ...incomingNewer, smoke: true }, resolveAs('0.0.28'))).toEqual({
      action: 'activate',
    });

    // Unpackaged current -> activate
    expect(classifySecondInstance({ ...current, packaged: false }, incomingNewer, resolveAs('0.0.28'))).toEqual({
      action: 'activate',
    });

    // Store current or store incoming -> activate
    expect(classifySecondInstance({ ...current, windowsStore: true }, incomingNewer, resolveAs('0.0.28'))).toEqual({
      action: 'activate',
    });
    expect(classifySecondInstance(current, { ...incomingNewer, windowsStore: true }, resolveAs('0.0.28'))).toEqual({
      action: 'activate',
    });

    // Unresolved executable path -> activate
    expect(classifySecondInstance(current, incomingNewer, { resolveTarget: () => null })).toEqual({
      action: 'activate',
    });
  });

  it('uses on-disk resolveHandoffTarget by default so a spoofed sender version cannot trigger downgrade or lie', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-classify-disk-'));
    try {
      const exe = join(dir, 'Portato.exe');
      mkdirSync(join(dir, 'resources', 'app'), { recursive: true });
      writeFileSync(exe, 'pe', 'utf8');
      writeFileSync(
        join(dir, 'resources', 'app', 'package.json'),
        JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.28' }),
        'utf8',
      );
      const canonical = realpathSync(exe);
      const s = statSync(canonical);
      expect(classifySecondInstance(current, { ...incomingNewer, execPath: exe, version: '9.9.9' })).toEqual({
        action: 'handoff',
        execPath: canonical,
        version: '0.0.28',
        size: s.size,
        mtimeMs: s.mtimeMs,
      });

      // Lower on-disk version rejects even with spoofed 9.9.9 sender payload.
      writeFileSync(
        join(dir, 'resources', 'app', 'package.json'),
        JSON.stringify({ name: '@mlx-node/desktop', version: '0.0.26' }),
        'utf8',
      );
      expect(classifySecondInstance(current, { ...incomingNewer, execPath: exe, version: '9.9.9' })).toEqual({
        action: 'activate',
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('classifyInstanceActivity', () => {
  it('returns busy for open turns, loading/degraded health, active work counters, or queued work', () => {
    expect(classifyInstanceActivity({ supervisorState: 'stopped', health: null, openTurns: 1 })).toBe('busy');
    expect(classifyInstanceActivity({ supervisorState: 'idle', health: undefined, openTurns: 2 })).toBe('busy');
    expect(classifyInstanceActivity({ supervisorState: 'running', health: { status: 'loading' }, openTurns: 0 })).toBe(
      'busy',
    );
    expect(classifyInstanceActivity({ supervisorState: 'running', health: { status: 'degraded' }, openTurns: 0 })).toBe(
      'busy',
    );
    expect(
      classifyInstanceActivity({
        supervisorState: 'running',
        health: { status: 'ok', work: { inFlight: 1 } },
        openTurns: 0,
      }),
    ).toBe('busy');
    expect(
      classifyInstanceActivity({
        supervisorState: 'running',
        health: { status: 'ok', work: { writerActive: true } },
        openTurns: 0,
      }),
    ).toBe('busy');
    expect(
      classifyInstanceActivity({
        supervisorState: 'running',
        health: { status: 'ok', work: { waitingWriters: 1 } },
        openTurns: 0,
      }),
    ).toBe('busy');
    expect(
      classifyInstanceActivity({
        supervisorState: 'running',
        health: { status: 'ok', queue: { depth: 2 } },
        openTurns: 0,
      }),
    ).toBe('busy');
  });

  it('returns idle when health reports zero active work or supervisor is stopped/idle with no open turns', () => {
    expect(classifyInstanceActivity({ supervisorState: 'running', health: { status: 'ok' }, openTurns: 0 })).toBe(
      'idle',
    );
    expect(
      classifyInstanceActivity({
        supervisorState: 'running',
        health: { status: 'ok', work: { inFlight: 0, writerActive: false, waitingWriters: 0 }, queue: { depth: 0 } },
        openTurns: 0,
      }),
    ).toBe('idle');
    expect(classifyInstanceActivity({ supervisorState: 'stopped', health: null, openTurns: 0 })).toBe('idle');
    expect(classifyInstanceActivity({ supervisorState: 'idle', health: undefined, openTurns: 0 })).toBe('idle');
  });

  it('returns unknown (never idle) when health is missing/failed while supervisor is active or unknown', () => {
    for (const supervisorState of ['running', 'starting', 'restarting', 'lying', 'failed', null, undefined]) {
      expect(classifyInstanceActivity({ supervisorState, health: null, openTurns: 0 }), String(supervisorState)).toBe(
        'unknown',
      );
      expect(
        classifyInstanceActivity({ supervisorState, health: undefined, openTurns: 0 }),
        String(supervisorState),
      ).toBe('unknown');
    }
  });
});

describe('formatVersionHandoffPrompt and formatLockLossWarning', () => {
  it('always defaults to Keep current (defaultId: 0) and includes Location for busy, unknown, and idle activity', () => {
    const execPath = 'C:\\Users\\me\\AppData\\Local\\Programs\\Portato\\Portato.exe';

    const busy = formatVersionHandoffPrompt({
      appName: 'Portato',
      currentVersion: '0.0.27',
      incomingVersion: '0.0.28',
      execPath,
      activity: 'busy',
    });
    expect(busy).toEqual({
      title: 'Switch to Portato 0.0.28?',
      message: 'Portato 0.0.28 was launched while Portato 0.0.27 is busy.',
      detail: `Switching now will interrupt the active request and restart into Portato 0.0.28.\n\nLocation: ${execPath}`,
      buttons: ['Keep current', 'Switch to 0.0.28'],
      defaultId: 0,
      cancelId: 0,
    });

    const unknown = formatVersionHandoffPrompt({
      appName: 'Portato',
      currentVersion: '0.0.27',
      incomingVersion: '0.0.28',
      execPath,
      activity: 'unknown',
    });
    expect(unknown).toEqual({
      title: 'Switch to Portato 0.0.28?',
      message: 'Portato 0.0.28 was launched while Portato 0.0.27 is already running.',
      detail: `Switch to Portato 0.0.28? Any active request or download in Portato 0.0.27 will be stopped before restarting.\n\nLocation: ${execPath}`,
      buttons: ['Keep current', 'Switch to 0.0.28'],
      defaultId: 0,
      cancelId: 0,
    });

    const idle = formatVersionHandoffPrompt({
      appName: 'Portato',
      currentVersion: '0.0.27',
      incomingVersion: '0.0.28',
      execPath,
      activity: 'idle',
    });
    expect(idle).toEqual({
      ...unknown,
      defaultId: 0,
    });
  });

  it('uses verified older-version copy when known and generic copy when runningVersion is null', () => {
    expect(
      formatLockLossWarning({
        appName: 'Portato',
        currentVersion: '0.0.27',
        runningVersion: '0.0.25',
        platform: 'win32',
      }),
    ).toEqual({
      title: 'Portato 0.0.27 could not start',
      message: 'Portato 0.0.27 could not start because an older version (0.0.25) is already running.',
      detail: 'Quit the running Portato from the system tray, then open Portato 0.0.27 again.',
    });

    expect(
      formatLockLossWarning({
        appName: 'Portato',
        currentVersion: '0.0.27',
        runningVersion: null,
        platform: 'darwin',
      }),
    ).toEqual({
      title: 'Portato 0.0.27 could not start',
      message: 'Portato 0.0.27 could not start because another instance is already running.',
      detail:
        'If it is shutting down, wait a moment and try again. Otherwise, quit the running Portato from the menu bar and open Portato 0.0.27 again.',
    });
  });

  it('formats staged update notices with platform-appropriate restart instructions', () => {
    expect(
      formatStagedUpdateNotice({
        appName: 'Portato',
        incomingVersion: '0.0.28',
        platform: 'darwin',
      }),
    ).toEqual({
      title: 'An update is ready to install',
      message: 'Portato already has an update staged to install on restart.',
      detail:
        'Restart Portato from the menu bar to finish installing the staged update before switching to Portato 0.0.28.',
      buttons: ['OK'],
    });

    expect(
      formatStagedUpdateNotice({
        appName: 'Portato',
        incomingVersion: '0.0.28',
        platform: 'win32',
      }),
    ).toEqual({
      title: 'An update is ready to install',
      message: 'Portato already has an update staged to install on restart.',
      detail:
        'Restart Portato from the system tray to finish installing the staged update before switching to Portato 0.0.28.',
      buttons: ['OK'],
    });
  });
});

describe('detectLegacyRunningVersion', () => {
  let root: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-legacy-ledger-'));
  });

  afterEach(() => {
    rmSync(root, { recursive: true, force: true });
  });

  function writeLedger(name: string, lines: readonly string[]): void {
    const dir = join(root, 'ledger');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, name), `${lines.join('\n')}\n`, 'utf8');
  }

  it('returns the newest alive ledger version that is strictly older than current', () => {
    writeLedger('main-1000-111.1.jsonl', [
      JSON.stringify({ v: 1, t: 1000, m: 0, p: '111.1000', n: 1, k: 'proc', role: 'main', pid: 111, ver: '0.0.25' }),
    ]);
    writeLedger('main-2000-222.1.jsonl', [
      JSON.stringify({ v: 1, t: 2000, m: 0, p: '222.2000', n: 1, k: 'proc', role: 'main', pid: 222, ver: '0.0.26' }),
    ]);

    expect(
      detectLegacyRunningVersion(
        root,
        { version: '0.0.27', pid: 999 },
        { isPidAlive: (pid) => pid === 111 || pid === 222 },
      ),
    ).toBe('0.0.26');
  });

  it('skips dead PIDs, current PID, cleanly exited ledgers, and same/newer versions', () => {
    // Dead newest PID
    writeLedger('main-5000-555.1.jsonl', [JSON.stringify({ k: 'proc', role: 'main', pid: 555, ver: '0.0.26' })]);
    // Alive but cleanly quit
    writeLedger('main-4000-444.1.jsonl', [
      JSON.stringify({ k: 'proc', role: 'main', pid: 444, ver: '0.0.26' }),
      JSON.stringify({ k: 'intent', what: 'panel.stop', cause: 'user.app_quit' }),
    ]);
    // Alive but same version (e.g. concurrent MSIX copy)
    writeLedger('main-3000-333.1.jsonl', [JSON.stringify({ k: 'proc', role: 'main', pid: 333, ver: '0.0.27' })]);
    // Alive but newer version
    writeLedger('main-2500-250.1.jsonl', [JSON.stringify({ k: 'proc', role: 'main', pid: 250, ver: '0.0.28' })]);
    // Current PID itself
    writeLedger('main-2400-999.1.jsonl', [JSON.stringify({ k: 'proc', role: 'main', pid: 999, ver: '0.0.25' })]);
    // Older alive process without clean exit
    writeLedger('main-1000-111.1.jsonl', [JSON.stringify({ k: 'proc', role: 'main', pid: 111, ver: '0.0.25' })]);

    const alive = new Set([111, 250, 333, 444, 999]);
    expect(
      detectLegacyRunningVersion(root, { version: '0.0.27', pid: 999 }, { isPidAlive: (pid) => alive.has(pid) }),
    ).toBe('0.0.25');
  });

  it('returns null when ledger directory is missing or contains no eligible older live process', () => {
    expect(detectLegacyRunningVersion(join(root, 'missing'), { version: '0.0.27', pid: 999 })).toBeNull();

    writeLedger('not-a-ledger.txt', ['hello']);
    writeLedger('main-1000-111.1.jsonl', ['{corrupt']);
    expect(detectLegacyRunningVersion(root, { version: '0.0.27', pid: 999 }, { isPidAlive: () => true })).toBeNull();
  });
});

describe('classifyLockLoss', () => {
  const current = {
    version: '0.0.27',
    execPath: 'C:\\Portato-0.0.27\\Portato.exe',
    pid: 200,
    smoke: false,
  };

  const liveOwner: InstanceOwnerRecord = {
    protocol: SINGLE_INSTANCE_PROTOCOL,
    version: '0.0.27',
    execPath: 'C:\\Portato-0.0.27\\Portato.exe',
    pid: 100,
    windowsStore: false,
    startedAt: 1_700_000_000_000,
  };

  it('exits silently for smoke runs and when a live post-fix owner holds the lock', () => {
    expect(classifyLockLoss(null, { ...current, smoke: true }, { legacyVersion: () => '0.0.25' })).toEqual({
      action: 'exit-silent',
    });

    expect(
      classifyLockLoss(liveOwner, current, {
        isPidAlive: (pid) => pid === liveOwner.pid,
        legacyVersion: () => '0.0.25',
      }),
    ).toEqual({ action: 'exit-silent' });
  });

  it('warns when no owner file exists or the owner PID is stale/dead', () => {
    expect(classifyLockLoss(null, current, { legacyVersion: () => '0.0.26' })).toEqual({
      action: 'warn-older-running',
      runningVersion: '0.0.26',
    });

    expect(classifyLockLoss(null, current, { legacyVersion: () => null })).toEqual({
      action: 'warn-older-running',
      runningVersion: null,
    });

    expect(
      classifyLockLoss(liveOwner, current, {
        isPidAlive: () => false,
        legacyVersion: () => '0.0.25',
      }),
    ).toEqual({
      action: 'warn-older-running',
      runningVersion: '0.0.25',
    });
  });
});

describe('main/index.ts single-instance ownership and handoff invariants', () => {
  const indexSource = readFileSync(join(import.meta.dirname, '..', 'src', 'main', 'index.ts'), 'utf8');

  it('releases the lock before deleting its per-owner file and never removes owner files inside shutdown()', () => {
    const shutdownStart = indexSource.indexOf('async function shutdown()');
    expect(shutdownStart).toBeGreaterThan(-1);
    const shutdownBody = indexSource.slice(shutdownStart);
    expect(shutdownBody).not.toContain('removeInstanceOwnerFile');

    const releaseStart = indexSource.indexOf('function releaseSingleInstanceOwnership()');
    const releaseEnd = indexSource.indexOf('\n}\n', releaseStart);
    expect(releaseStart).toBeGreaterThan(-1);
    expect(releaseEnd).toBeGreaterThan(releaseStart);
    const releaseBody = indexSource.slice(releaseStart, releaseEnd);
    const releaseLockPos = releaseBody.indexOf('app.releaseSingleInstanceLock()');
    const removeOwnerPos = releaseBody.indexOf('removeInstanceOwnerFile(');
    expect(releaseLockPos).toBeGreaterThan(-1);
    expect(removeOwnerPos).toBeGreaterThan(releaseLockPos);

    expect(indexSource).toContain("app.on('will-quit', releaseSingleInstanceOwnership)");
    const relaunchStart = indexSource.indexOf('relaunch: () => {');
    const relaunchEnd = indexSource.indexOf('quit: () => app.quit()', relaunchStart);
    const relaunchBody = indexSource.slice(relaunchStart, relaunchEnd);
    expect(relaunchBody.indexOf('releaseSingleInstanceOwnership()')).toBeGreaterThan(-1);
    expect(relaunchBody.indexOf('releaseSingleInstanceOwnership()')).toBeLessThan(
      relaunchBody.indexOf('app.relaunch('),
    );
    expect(indexSource).toContain("process.on('exit'");
    expect(indexSource).toContain('readLiveInstanceOwner(userDataDir, process.pid)');
    expect(indexSource).toContain('readLiveInstanceOwner(primaryUserDataDir, process.pid)');
  });

  it('retries requestSingleInstanceLock once on missing/dead owner before entering handleLockLoss', () => {
    const firstLock = indexSource.indexOf('app.requestSingleInstanceLock(currentInstancePayload)');
    const retryLock = indexSource.indexOf('app.requestSingleInstanceLock(currentInstancePayload)', firstLock + 1);
    const lockLossCall = indexSource.indexOf('handleLockLoss(userDataDir)');
    expect(firstLock).toBeGreaterThan(-1);
    expect(retryLock).toBeGreaterThan(firstLock);
    expect(lockLossCall).toBeGreaterThan(retryLock);
  });

  it('handles second-instance handoff off the main thread with single-flight, probe tracking, staged-update guard, and non-blocking relaunch', () => {
    const secondInstanceStart = indexSource.indexOf("app.on('second-instance'");
    const secondInstanceEnd = indexSource.indexOf("app.on('window-all-closed'", secondInstanceStart);
    expect(secondInstanceStart).toBeGreaterThan(-1);
    expect(secondInstanceEnd).toBeGreaterThan(secondInstanceStart);
    const handlerBody = indexSource.slice(secondInstanceStart, secondInstanceEnd);
    expect(handlerBody).toContain('if (quitting || handoffInFlight || pendingHandoffProbes > 0)');
    expect(handlerBody).toContain('shouldInspectSecondInstance(');
    expect(handlerBody).toContain('handoffInFlight = true;');
    expect(handlerBody).toContain('handleSecondInstanceHandoff(candidate.execPath)');
    expect(handlerBody).not.toContain('resolveHandoffTarget(');
    expect(handlerBody).not.toContain('classifySecondInstance(');
    expect(handlerBody).not.toContain('launchVisibility.requestHandoff(');
    expect(handlerBody).not.toContain('app.quit()');

    const probeStart = indexSource.indexOf('function probeHandoffTarget(');
    const handoffStart = indexSource.indexOf('async function handleSecondInstanceHandoff(');
    const handoffEnd = indexSource.indexOf('\nfunction wire()', handoffStart);
    expect(probeStart).toBeGreaterThan(-1);
    expect(handoffStart).toBeGreaterThan(probeStart);
    expect(handoffEnd).toBeGreaterThan(handoffStart);
    const probeBody = indexSource.slice(probeStart, handoffStart);
    expect(probeBody).toContain('pendingHandoffProbes += 1;');
    expect(probeBody).toContain('resolveHandoffTargetAsync(');
    expect(probeBody).toContain('pendingHandoffProbes -= 1;');
    expect(probeBody).toContain('withHandoffTimeout(');
    expect(probeBody).toContain('HANDOFF_VALIDATE_TIMEOUT_MS');

    const handoffBody = indexSource.slice(handoffStart, handoffEnd);
    const firstProbe = handoffBody.indexOf('probeHandoffTarget(candidateExecPath)');
    const firstStagedCheck = handoffBody.indexOf("updates?.status() === 'ready'");
    const showBoxPos = handoffBody.indexOf('dialog.showMessageBox(');
    const postDialogStagedCheck = handoffBody.indexOf("updates?.status() === 'ready'", showBoxPos);
    const revalidatePos = handoffBody.indexOf('probeHandoffTarget(target.execPath)', showBoxPos);
    const sameTargetPos = handoffBody.indexOf('isSameHandoffTarget(rechecked, target)', revalidatePos);
    const requestHandoffPos = handoffBody.indexOf('launchVisibility.requestHandoff(rechecked)', sameTargetPos);
    expect(firstProbe).toBeGreaterThan(-1);
    expect(firstStagedCheck).toBeGreaterThan(firstProbe);
    expect(showBoxPos).toBeGreaterThan(firstStagedCheck);
    expect(postDialogStagedCheck).toBeGreaterThan(showBoxPos);
    expect(revalidatePos).toBeGreaterThan(postDialogStagedCheck);
    expect(sameTargetPos).toBeGreaterThan(revalidatePos);
    expect(requestHandoffPos).toBeGreaterThan(sameTargetPos);
    expect(handoffBody).toContain('showStagedUpdateNotice(target.version)');
    expect(handoffBody).not.toContain('resolveHandoffTarget(');

    const quitStart = indexSource.indexOf('createQuitHandler({');
    const quitEnd = indexSource.indexOf('shouldRelaunch:', quitStart);
    expect(quitStart).toBeGreaterThan(-1);
    expect(quitEnd).toBeGreaterThan(quitStart);
    const installUpdateSection = indexSource.slice(quitStart, quitEnd);
    expect(installUpdateSection).toContain('updates?.installOnQuit(completeQuit) ?? false');

    const relaunchStart = indexSource.indexOf('relaunch: () => {');
    const relaunchEnd = indexSource.indexOf('quit: () => app.quit()', relaunchStart);
    const relaunchBody = indexSource.slice(relaunchStart, relaunchEnd);
    expect(relaunchBody).toContain('launchVisibility.takeHandoffTarget()');
    expect(relaunchBody).not.toContain('resolveHandoffTarget(');
    expect(relaunchBody).toContain('app.relaunch({ execPath: approvedTarget.execPath, args: [] })');
    expect(relaunchBody).toContain('app.relaunch({ args: argsAfterRestart(process.argv) })');

    const exitBlockedLine = indexSource.slice(relaunchEnd, relaunchEnd + 220);
    expect(exitBlockedLine).toContain('exitBlocked: () => pendingHandoffProbes > 0');
  });
});
