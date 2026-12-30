import { spawn, spawnSync, type ChildProcess, type SpawnOptions } from 'node:child_process';
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { connect, createServer, type AddressInfo, type Server } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { PassThrough } from 'node:stream';

import {
  agentTagFromBinPath,
  managedAgentBinPath,
  probeAgentInstall,
  MLX_AGENT_BIN_ENV,
  MLX_AGENT_TAG_ENV,
  MLX_AGENT_MIN_RELEASE,
  type AgentInstallProbe,
} from '@mlx-node/agent/binary';
import { describe, expect, it, vi, afterEach, beforeEach } from 'vitest';

import {
  acquireInstallLock,
  agentAssetName,
  lockDirPath,
  agentUpdateStatus,
  launchGrokAgent,
  leasePinnedManaged,
  leaseProbePath,
  writeLeaseMarker,
  applyAgentUpdate,
  downloadAgentBinary,
  markerProbePath,
  parseLockMarker,
  releaseInstallLock,
  removeIfUnchanged,
  resolveAgentBinary,
  scanMembers,
  resolveReleaseTag,
} from '../../packages/cli/src/commands/agent/grok-build.js';
import { run } from '../../packages/cli/src/commands/agent/index.js';
import { parseServeArgs } from '../../packages/cli/src/commands/serve-args.js';
import { AGENT_HOST_THINKING } from '../../packages/server/src/host/agent-thinking.js';

// No test invokes the first-run download wizard.
vi.mock('../../packages/cli/src/commands/download-model.js', () => ({
  run: async () => {
    throw new Error('unexpected production wizard download in agent-update test');
  },
}));

const MANAGED = { source: 'managed', path: '/m/mlx-agent' } satisfies Partial<AgentInstallProbe>;

function status(overrides: Partial<AgentInstallProbe> = {}): () => AgentInstallProbe {
  return () => ({ managedTag: 'mlx-agent-v0.2.0', effectiveTag: 'mlx-agent-v0.2.0', ...MANAGED, ...overrides });
}

const EXE = process.platform === 'win32' ? '.exe' : '';

/** `tar.gz` of `dir/agent-bin`. macOS tar otherwise adds a second `._agent-bin` file for its extended attributes. */
function packAgentBin(dir: string) {
  return spawnSync('tar', ['-czf', '-', '-C', dir, 'agent-bin'], { env: { ...process.env, COPYFILE_DISABLE: '1' } });
}
const versioned = (home: string, tag: string) => join(home, '.mlx-node', 'bin', `${tag}${EXE}`);
const mkdirBin = (home: string) => mkdirSync(join(home, '.mlx-node', 'bin'), { recursive: true });

/**
 * Download and release-resolution tests exercise `agentAssetName()` with the
 * host's `process.platform`/`process.arch`, which rejects non-arm64 non-Windows
 * hosts (including `ubuntu-latest` x64 CI). Override only `process.arch` so
 * OS-dependent fs/socket/spawn behavior stays authentic to the host.
 */
function stubSupportedAgentArch(): () => void {
  if (process.platform === 'win32' || process.arch === 'arm64') return () => {};
  const archDesc = Object.getOwnPropertyDescriptor(process, 'arch');
  Object.defineProperty(process, 'arch', { value: 'arm64', configurable: true, enumerable: true });
  return () => {
    if (archDesc !== undefined) Object.defineProperty(process, 'arch', archDesc);
  };
}

async function withHostPlatform<T>(
  platform: NodeJS.Platform,
  arch: NodeJS.Architecture,
  fn: () => Promise<T>,
): Promise<T> {
  const platformDesc = Object.getOwnPropertyDescriptor(process, 'platform');
  const archDesc = Object.getOwnPropertyDescriptor(process, 'arch');
  Object.defineProperty(process, 'platform', { value: platform, configurable: true, enumerable: true });
  Object.defineProperty(process, 'arch', { value: arch, configurable: true, enumerable: true });
  try {
    return await fn();
  } finally {
    if (platformDesc !== undefined) Object.defineProperty(process, 'platform', platformDesc);
    if (archDesc !== undefined) Object.defineProperty(process, 'arch', archDesc);
  }
}

describe('probeAgentInstall', () => {
  it('honors the MLX_AGENT_BIN pin', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      const bin = join(root, 'custom-agent');
      writeFileSync(bin, 'x');
      const probe = probeAgentInstall(undefined, { [MLX_AGENT_BIN_ENV]: bin }, root);
      expect(probe).toMatchObject({ source: 'env', path: bin });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects a missing MLX_AGENT_BIN path', () => {
    expect(() => probeAgentInstall(undefined, { [MLX_AGENT_BIN_ENV]: '/no/such/bin' })).toThrow(MLX_AGENT_BIN_ENV);
  });

  it('resolves the versioned binary the .tag pointer names', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(versioned(root, 'mlx-agent-v0.5.3'), 'v053');
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.5.3');
      const probe = probeAgentInstall(root, {}, root);
      expect(probe).toMatchObject({
        source: 'managed',
        path: versioned(root, 'mlx-agent-v0.5.3'),
        managedTag: 'mlx-agent-v0.5.3',
      });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('prefers the versioned binary the pointer names while an older versioned file remains', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(versioned(root, 'mlx-agent-v0.2.0'), 'v020');
      writeFileSync(versioned(root, 'mlx-agent-v0.5.3'), 'v053');
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.5.3');
      const probe = probeAgentInstall(root, {}, root);
      expect(probe).toMatchObject({ source: 'managed', path: versioned(root, 'mlx-agent-v0.5.3') });
      expect(readFileSync(probe.path!, 'utf-8')).toBe('v053');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('treats an orphaned .tag pointer as a broken cache, not a legacy binary', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      const legacy = managedAgentBinPath(root);
      // The versioned file the pointer names is gone; the leftover
      // unversioned binary predates tagging, so it must NOT inherit the
      // orphaned tag — reporting v0.2.0 would suppress the update that
      // repairs this cache.
      writeFileSync(legacy, 'legacy');
      writeFileSync(`${legacy}.tag`, 'mlx-agent-v0.2.0');
      const probe = probeAgentInstall(root, {}, root);
      expect(probe).toMatchObject({ source: 'none', managedTag: undefined });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('treats an orphaned .tag pointer as no install', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.2.0');
      const probe = probeAgentInstall(root, {}, root);
      expect(probe).toMatchObject({ source: 'none', managedTag: undefined });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('honors an MLX_AGENT_TAG pin over a different cached tag', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(versioned(root, 'mlx-agent-v0.5.3'), 'v053');
      writeFileSync(versioned(root, 'mlx-agent-v0.6.0'), 'v060');
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.6.0');
      const probe = probeAgentInstall(
        root,
        { [MLX_AGENT_TAG_ENV]: 'mlx-agent-v0.5.3' },
        root,
        undefined,
        writeLeaseMarker,
      );
      // The pin selects its exact release even though the pointer names a newer one.
      expect(probe).toMatchObject({
        source: 'managed',
        path: versioned(root, 'mlx-agent-v0.5.3'),
        managedTag: 'mlx-agent-v0.6.0',
        effectiveTag: 'mlx-agent-v0.5.3',
      });
      // A cache-hit pin must be leased too: another process's sweep can
      // delete the binary between this probe and the actual spawn.
      expect(existsSync(`${probe.path}.lease-${process.pid}`)).toBe(true);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('runs the bundled agent over an older managed one, which a Store build cannot update', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(versioned(root, 'mlx-agent-v0.5.0'), 'v050');
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.5.0');
      const bundled = join(root, 'app', 'native', `mlx-agent${EXE}`);
      mkdirSync(dirname(bundled), { recursive: true });
      writeFileSync(bundled, 'bundled');
      writeFileSync(`${bundled}.tag`, MLX_AGENT_MIN_RELEASE);
      const probe = probeAgentInstall(root, {}, root, bundled);
      expect(probe).toMatchObject({ source: 'bundled', path: bundled, effectiveTag: MLX_AGENT_MIN_RELEASE });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('resolves the bundled binary when its stamped tag matches the pin', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(versioned(root, 'mlx-agent-v0.6.0'), 'v060');
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.6.0');
      // The packaged app bundles exactly the pinned release, but the
      // managed cache lacks it — a managed miss must not trigger a
      // download when the bundle already carries that tag (offline
      // launches would fail for nothing).
      const bundled = join(root, 'app', 'native', `mlx-agent${EXE}`);
      mkdirSync(dirname(bundled), { recursive: true });
      writeFileSync(bundled, 'bundled-v053');
      writeFileSync(`${bundled}.tag`, 'mlx-agent-v0.5.3');
      const probe = probeAgentInstall(root, { [MLX_AGENT_TAG_ENV]: 'mlx-agent-v0.5.3' }, root, bundled);
      expect(probe).toMatchObject({
        source: 'bundled',
        path: bundled,
        bundledTag: 'mlx-agent-v0.5.3',
        effectiveTag: 'mlx-agent-v0.5.3',
      });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('resolves none when the pinned release is not cached', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(versioned(root, 'mlx-agent-v0.5.3'), 'v053');
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.5.3');
      // Cached v0.5.3 must not satisfy a v0.6.0 pin — the launcher downloads it.
      const probe = probeAgentInstall(root, { [MLX_AGENT_TAG_ENV]: 'mlx-agent-v0.6.0' }, root);
      expect(probe).toMatchObject({ source: 'none', managedTag: 'mlx-agent-v0.5.3' });
      expect(probe.path).toBeUndefined();
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects a malformed MLX_AGENT_TAG pin at probe time', () => {
    const root = mkdtempSync(join(tmpdir(), 'probe-'));
    try {
      mkdirBin(root);
      writeFileSync(versioned(root, 'mlx-agent-v0.5.3'), 'v053');
      writeFileSync(`${managedAgentBinPath(root)}.tag`, 'mlx-agent-v0.5.3');
      expect(() => probeAgentInstall(root, { [MLX_AGENT_TAG_ENV]: 'mlx-agent-latest' }, root)).toThrow(
        MLX_AGENT_TAG_ENV,
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe('resolveAgentBinary', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;
  let savedTag: string | undefined;
  let restoreArch = () => {};

  beforeEach(() => {
    savedTag = process.env[MLX_AGENT_TAG_ENV];
    delete process.env[MLX_AGENT_TAG_ENV];
    restoreArch = stubSupportedAgentArch();
    fetchSpy = vi.spyOn(globalThis, 'fetch');
  });
  afterEach(() => {
    restoreArch();
    if (savedTag === undefined) delete process.env[MLX_AGENT_TAG_ENV];
    else process.env[MLX_AGENT_TAG_ENV] = savedTag;
    fetchSpy.mockRestore();
  });

  it('leases a cached pinned binary under the install lock', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-resolve-'));
    try {
      mkdirBin(home);
      writeFileSync(versioned(home, 'mlx-agent-v0.5.3'), 'v053');
      writeFileSync(`${managedAgentBinPath(home)}.tag`, 'mlx-agent-v0.6.0');
      const env = { [MLX_AGENT_TAG_ENV]: 'mlx-agent-v0.5.3' };
      // `home` doubles as a non-repo root so the vendored probe stays cold.
      const bin = await resolveAgentBinary(home, env, home);
      expect(bin).toBe(versioned(home, 'mlx-agent-v0.5.3'));
      // The serialized lease survives — it is what a concurrent unpinned
      // sweep consults before deleting this binary.
      expect(existsSync(`${bin}.lease-${process.pid}`)).toBe(true);
      // The lock is released once the lease is in place.
      expect(existsSync(`${managedAgentBinPath(home)}.lock`)).toBe(false);
      expect(fetchSpy).not.toHaveBeenCalled();
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('leases an unpinned managed hit the same way — the sweep protects it until spawn', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-resolve-'));
    try {
      mkdirBin(home);
      writeFileSync(versioned(home, 'mlx-agent-v0.5.3'), 'v053');
      writeFileSync(`${managedAgentBinPath(home)}.tag`, 'mlx-agent-v0.5.3');
      // No pin: the pointer resolves the managed cache — the same
      // probe→spawn gap a concurrent updater's sweep can hit.
      const bin = await resolveAgentBinary(home, {}, home);
      expect(bin).toBe(versioned(home, 'mlx-agent-v0.5.3'));
      expect(existsSync(`${bin}.lease-${process.pid}`)).toBe(true);
      expect(existsSync(`${managedAgentBinPath(home)}.lock`)).toBe(false);
      expect(fetchSpy).not.toHaveBeenCalled();
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('does not lease a non-managed path — no sweep can touch it', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-resolve-'));
    try {
      const bin = join(home, 'custom-agent');
      writeFileSync(bin, 'x');
      const resolved = await resolveAgentBinary(home, { [MLX_AGENT_BIN_ENV]: bin }, home);
      expect(resolved).toBe(bin);
      expect(existsSync(`${bin}.lease-${process.pid}`)).toBe(false);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('leases a cache miss too — the download is not safe from the next sweep', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-resolve-'));
    try {
      mkdirBin(home);
      const file = join(home, 'agent-bin');
      writeFileSync(file, 'v053');
      const packed = packAgentBin(home);
      rmSync(file, { force: true });
      const sha = createHash('sha256').update(packed.stdout).digest('hex');
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        if (u.endsWith('.sha256')) return new Response(sha);
        if (u.endsWith('.tar.gz')) return new Response(new Uint8Array(packed.stdout));
        return new Response('nope', { status: 404 });
      });
      // Nothing cached and metadata 404s → the download path must return
      // the fallback (minimum) binary already leased under the lock, or a
      // second install's sweep can remove it before the launcher finishes
      // serve startup.
      const bin = await resolveAgentBinary(home, {}, home);
      expect(bin).toBe(versioned(home, MLX_AGENT_MIN_RELEASE));
      expect(existsSync(`${bin}.lease-${process.pid}`)).toBe(true);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('downloads the pinned release when the cache cannot satisfy it', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-resolve-'));
    try {
      mkdirBin(home);
      writeFileSync(versioned(home, 'mlx-agent-v0.6.0'), 'v060');
      writeFileSync(`${managedAgentBinPath(home)}.tag`, 'mlx-agent-v0.6.0');
      process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.5.3';

      const file = join(home, 'agent-bin');
      writeFileSync(file, 'v053');
      const packed = packAgentBin(home);
      rmSync(file, { force: true });
      expect(packed.status).toBe(0);
      const sha = createHash('sha256').update(packed.stdout).digest('hex');
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        if (u.endsWith('.sha256')) return new Response(sha);
        if (u.endsWith('.tar.gz')) return new Response(new Uint8Array(packed.stdout));
        return new Response('nope', { status: 404 });
      });

      const bin = await resolveAgentBinary(home, process.env, home);
      expect(bin).toBe(versioned(home, 'mlx-agent-v0.5.3'));
      // A pinned download is a side-install: the unpinned pointer is untouched.
      expect(readFileSync(`${managedAgentBinPath(home)}.tag`, 'utf-8')).toBe('mlx-agent-v0.6.0');
      // Freshly downloaded managed binaries carry the same locked lease as
      // cache hits — a concurrent updater's sweep must see it before spawn.
      expect(existsSync(`${bin}.lease-${process.pid}`)).toBe(true);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('leasePinnedManaged re-verifies under the lock and reports a swept binary', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-resolve-'));
    try {
      mkdirBin(home);
      const bin = versioned(home, 'mlx-agent-v0.2.0');
      writeFileSync(bin, 'v020');
      const managed = managedAgentBinPath(home);
      // Present → locked lease written, path returned.
      expect(await leasePinnedManaged(managed, bin)).toBe(bin);
      expect(existsSync(`${bin}.lease-${process.pid}`)).toBe(true);
      // Swept before the locked recheck → undefined, so the caller
      // downloads instead of spawning ENOENT.
      rmSync(bin);
      expect(await leasePinnedManaged(managed, bin)).toBeUndefined();
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });
});

describe('downloadAgentBinary', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;
  let restoreArch = () => {};

  beforeEach(() => {
    restoreArch = stubSupportedAgentArch();
    fetchSpy = vi.spyOn(globalThis, 'fetch');
  });
  afterEach(() => {
    restoreArch();
    fetchSpy.mockRestore();
  });

  /** Real tar.gz on stdout containing a single file holding `content`. */
  function makeTarball(dir: string, content: string): Buffer {
    const file = join(dir, 'agent-bin');
    writeFileSync(file, content);
    const out = packAgentBin(dir);
    rmSync(file, { force: true });
    expect(out.status, `tar pack failed: ${out.stderr?.toString()}`).toBe(0);
    return out.stdout;
  }

  function mockMirrors(tar: Buffer): string {
    const sha = createHash('sha256').update(tar).digest('hex');
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      if (u.endsWith('.sha256')) return new Response(sha);
      if (u.endsWith('.tar.gz')) return new Response(new Uint8Array(tar));
      return new Response('nope', { status: 404 });
    });
    return sha;
  }

  it('installs the versioned binary + pointer and never writes the unversioned base', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      mockMirrors(makeTarball(home, 'fake-agent-binary'));
      const dest = managedAgentBinPath(home);
      const path = await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(path).toBe(join(dirname(dest), `mlx-agent-v0.5.3${process.platform === 'win32' ? '.exe' : ''}`));
      expect(readFileSync(path, 'utf-8')).toBe('fake-agent-binary');
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.5.3');
      expect(existsSync(dest)).toBe(false);

      const probe = probeAgentInstall(home, {}, home);
      expect(probe).toMatchObject({ source: 'managed', path, managedTag: 'mlx-agent-v0.5.3' });
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('flips the pointer to the new versioned binary and keeps the prior release', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      const versionedName = (tag: string) => join(dirname(dest), `${tag}${process.platform === 'win32' ? '.exe' : ''}`);

      mockMirrors(makeTarball(home, 'v020'));
      const old = await downloadAgentBinary(dest, 'mlx-agent-v0.2.0');
      expect(old).toBe(versionedName('mlx-agent-v0.2.0'));

      mockMirrors(makeTarball(home, 'v053'));
      const current = await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(current).toBe(versionedName('mlx-agent-v0.5.3'));
      expect(readFileSync(current, 'utf-8')).toBe('v053');
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.5.3');
      // The prior release survives the sweep — it is the rollback target a
      // side-install's pointer dance can no longer destroy.
      expect(existsSync(old)).toBe(true);
      // The install lock is released once the install completes.
      expect(existsSync(`${dest}.lock`)).toBe(false);

      const probe = probeAgentInstall(home, {}, home);
      expect(probe).toMatchObject({ source: 'managed', path: current, managedTag: 'mlx-agent-v0.5.3' });
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('sweeps the legacy unversioned binary once a versioned pointer is live', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      // A pre-pointer install: unversioned binary, no .tag.
      mkdirSync(dirname(dest), { recursive: true });
      writeFileSync(dest, 'legacy-binary');

      mockMirrors(makeTarball(home, 'v053'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      // The pointer now resolves every launch to the versioned name — the
      // migrated unversioned binary is dead weight and must not linger.
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.5.3');
      expect(existsSync(dest)).toBe(false);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('keeps the unversioned base while there is no pointer, and when MLX_AGENT_BIN selects it', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const savedTag = process.env[MLX_AGENT_TAG_ENV];
    const savedBin = process.env[MLX_AGENT_BIN_ENV];
    try {
      const dest = managedAgentBinPath(home);
      const versionedName = (tag: string) => join(dirname(dest), `${tag}${process.platform === 'win32' ? '.exe' : ''}`);
      mkdirSync(dirname(dest), { recursive: true });
      writeFileSync(dest, 'legacy-binary');

      // A pinned side-install on a pointer-less legacy install leaves no
      // .tag — the unversioned base is still the resolvable default and
      // must survive the sweep.
      process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.5.3';
      mockMirrors(makeTarball(home, 'v053'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(existsSync(dest)).toBe(true);
      expect(existsSync(versionedName('mlx-agent-v0.5.3'))).toBe(true);

      // With the pointer now live, an $MLX_AGENT_BIN that selects exactly
      // the base path protects it — sweeping would break the user's pin.
      delete process.env[MLX_AGENT_TAG_ENV];
      process.env[MLX_AGENT_BIN_ENV] = dest;
      mockMirrors(makeTarball(home, 'v060'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.6.0');
      expect(existsSync(dest)).toBe(true);
      expect(readFileSync(dest, 'utf-8')).toBe('legacy-binary');

      // A symlinked override must protect it the same way: resolve()
      // normalizes text but never dereferences, so the comparison has to
      // match the override's real path against dest.
      const link = join(home, 'agent-link');
      symlinkSync(dest, link);
      process.env[MLX_AGENT_BIN_ENV] = link;
      mockMirrors(makeTarball(home, 'v070'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.7.0');
      expect(existsSync(dest)).toBe(true);
      expect(readFileSync(dest, 'utf-8')).toBe('legacy-binary');
    } finally {
      if (savedTag === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = savedTag;
      if (savedBin === undefined) delete process.env[MLX_AGENT_BIN_ENV];
      else process.env[MLX_AGENT_BIN_ENV] = savedBin;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('keeps an MLX_AGENT_BIN override selecting an older versioned cache entry', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const savedBin = process.env[MLX_AGENT_BIN_ENV];
    try {
      const dest = managedAgentBinPath(home);
      const versionedName = (tag: string) => join(dirname(dest), `${tag}${process.platform === 'win32' ? '.exe' : ''}`);

      // Pointer on v0.5.3; a leftover v0.2.0 the override does NOT name
      // plus v0.2.1 that the override selects via a symlink.
      mockMirrors(makeTarball(home, 'v053'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      writeFileSync(versionedName('mlx-agent-v0.2.0'), 'v020');
      writeFileSync(versionedName('mlx-agent-v0.2.1'), 'v021');
      const link = join(home, 'agent-link');
      symlinkSync(versionedName('mlx-agent-v0.2.1'), link);
      process.env[MLX_AGENT_BIN_ENV] = link;

      mockMirrors(makeTarball(home, 'v060'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.6.0');
      // The symlink's target inside the managed cache is a launchable
      // override — sweeping it would leave $MLX_AGENT_BIN dangling.
      expect(existsSync(versionedName('mlx-agent-v0.2.1'))).toBe(true);
      // The entry the override does NOT name is reclaimed as usual.
      expect(existsSync(versionedName('mlx-agent-v0.2.0'))).toBe(false);
      expect(existsSync(versionedName('mlx-agent-v0.6.0'))).toBe(true);

      // A DIRECT override pointing at the older versioned file gets the
      // same protection — not just symlinks.
      writeFileSync(versionedName('mlx-agent-v0.1.0'), 'v010');
      process.env[MLX_AGENT_BIN_ENV] = versionedName('mlx-agent-v0.1.0');
      mockMirrors(makeTarball(home, 'v070'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.7.0');
      expect(existsSync(versionedName('mlx-agent-v0.1.0'))).toBe(true);
    } finally {
      if (savedBin === undefined) delete process.env[MLX_AGENT_BIN_ENV];
      else process.env[MLX_AGENT_BIN_ENV] = savedBin;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('reuses an already-installed same-tag binary instead of renaming over it', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      const versionedName = join(dirname(dest), `mlx-agent-v0.5.3${process.platform === 'win32' ? '.exe' : ''}`);

      mockMirrors(makeTarball(home, 'first-install'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(readFileSync(versionedName, 'utf-8')).toBe('first-install');

      // A second install of the SAME tag (the concurrent-first-launch case:
      // both processes downloaded before either held the lock) adopts the
      // existing binary — renaming over a running `<tag>.exe` fails on
      // Windows. The pointer is repaired, the bytes are untouched.
      rmSync(`${dest}.tag`, { force: true });
      mockMirrors(makeTarball(home, 'second-install'));
      const path = await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(path).toBe(versionedName);
      expect(readFileSync(versionedName, 'utf-8')).toBe('first-install');
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.5.3');
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('keeps a pinned download as a side-install: pointer and prior release untouched', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      const dest = managedAgentBinPath(home);
      const versionedName = (tag: string) => join(dirname(dest), `${tag}${process.platform === 'win32' ? '.exe' : ''}`);

      // Active release: v0.6.0.
      delete process.env[MLX_AGENT_TAG_ENV];
      mockMirrors(makeTarball(home, 'v060'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.6.0');
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.6.0');

      // A pinned launch fetches v0.5.3 — it must not repoint the default or
      // sweep the active release.
      process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.5.3';
      mockMirrors(makeTarball(home, 'v053'));
      const path = await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(path).toBe(versionedName('mlx-agent-v0.5.3'));
      expect(readFileSync(path, 'utf-8')).toBe('v053');
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.6.0');
      expect(existsSync(versionedName('mlx-agent-v0.6.0'))).toBe(true);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('a later unpinned update keeps the prior release; side-installed binaries are reclaimed', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      const dest = managedAgentBinPath(home);
      const versionedName = (tag: string) => join(dirname(dest), `${tag}${process.platform === 'win32' ? '.exe' : ''}`);

      delete process.env[MLX_AGENT_TAG_ENV];
      mockMirrors(makeTarball(home, 'v060'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.6.0');

      // Side-install v0.5.3 for a pin.
      process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.5.3';
      mockMirrors(makeTarball(home, 'v053'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');

      // Later unpinned update to v0.7.0: the pointer's previous target
      // (v0.6.0) survives as the rollback release. The side-installed
      // v0.5.3 survives too — its lease names this (live) process, so a
      // sweep must not delete a binary a pinned launch can still resolve.
      delete process.env[MLX_AGENT_TAG_ENV];
      mockMirrors(makeTarball(home, 'v070'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.7.0');
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.7.0');
      expect(existsSync(versionedName('mlx-agent-v0.7.0'))).toBe(true);
      expect(existsSync(versionedName('mlx-agent-v0.6.0'))).toBe(true);
      expect(existsSync(versionedName('mlx-agent-v0.5.3'))).toBe(true);

      // A lease whose pinner is dead no longer protects the binary: the
      // next sweep removes both it and the stale lease.
      const staleBin = versionedName('mlx-agent-v0.1.0');
      writeFileSync(staleBin, 'v010');
      writeFileSync(`${staleBin}.lease-999999`, '');
      mockMirrors(makeTarball(home, 'v080'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.8.0');
      expect(existsSync(staleBin)).toBe(false);
      expect(existsSync(`${staleBin}.lease-999999`)).toBe(false);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('sweeps a fresh-mtime lease whose pinner is dead — liveness, not age, decides', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      delete process.env[MLX_AGENT_TAG_ENV];
      const dest = managedAgentBinPath(home);
      mkdirBin(home);
      const staleBin = versioned(home, 'mlx-agent-v0.1.0');
      writeFileSync(staleBin, 'v010');
      // A marker a dead pinner JUST wrote (or another sweeper refreshed):
      // mtime is no alibi — the recorded pid is dead, so both it and the
      // binary it names go. 999999 cannot be live on any real host.
      const lease = `${staleBin}.lease-999999`;
      writeFileSync(lease, '');
      mockMirrors(makeTarball(home, 'v053'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(existsSync(staleBin)).toBe(false);
      expect(existsSync(lease)).toBe(false);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('sweeps an aged lease whose live pid cannot prove ownership (recycled pid)', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      delete process.env[MLX_AGENT_TAG_ENV];
      const dest = managedAgentBinPath(home);
      mkdirBin(home);
      const staleBin = versioned(home, 'mlx-agent-v0.1.0');
      writeFileSync(staleBin, 'v010');
      // A crashed pinner's marker whose pid the OS handed to us: live pid,
      // no endpoint. Aged past the mid-bind grace so only a REAL owner —
      // not merely a reused pid — protects the binary.
      const lease = `${staleBin}.lease-${process.pid}`;
      writeFileSync(lease, '');
      const aged = new Date(Date.now() - 60_000);
      utimesSync(lease, aged, aged);
      mockMirrors(makeTarball(home, 'v053'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(existsSync(staleBin)).toBe(false);
      expect(existsSync(lease)).toBe(false);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('keeps an aged lease whose probe endpoint still answers', { timeout: 20_000 }, async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      delete process.env[MLX_AGENT_TAG_ENV];
      const dest = managedAgentBinPath(home);
      mkdirBin(home);
      const bin = versioned(home, 'mlx-agent-v0.2.0');
      writeFileSync(bin, 'v020');
      writeLeaseMarker(bin);
      const lease = `${bin}.lease-${process.pid}`;
      expect(existsSync(lease)).toBe(true);
      // The marker file lands synchronously; the endpoint binds async —
      // poll for it so the sweep exercises the live-endpoint path rather
      // than the fresh-marker grace.
      const probe = leaseProbePath(lease);
      for (let i = 0; i < 100; i++) {
        const up = await new Promise<boolean>((res) => {
          const sock = connect(probe);
          sock.once('connect', () => {
            sock.destroy();
            res(true);
          });
          sock.once('error', () => res(false));
        });
        if (up) break;
        await new Promise((r) => setTimeout(r, 25));
      }
      // Past the mid-bind grace: only a live endpoint may keep the lease.
      const aged = new Date(Date.now() - 60_000);
      utimesSync(lease, aged, aged);
      mockMirrors(makeTarball(home, 'v053'));
      await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(existsSync(bin)).toBe(true);
      expect(existsSync(lease)).toBe(true);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('refreshes a stale marker on re-lease so the mid-bind grace covers pid reuse', () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      mkdirBin(home);
      const bin = versioned(home, 'mlx-agent-v0.2.0');
      writeFileSync(bin, 'v020');
      // Simulate the recycled-pid case: a marker OUR dead predecessor left,
      // aged past the sweep's mid-bind grace.
      const lease = `${bin}.lease-${process.pid}`;
      writeFileSync(lease, '');
      const aged = new Date(Date.now() - 60_000);
      utimesSync(lease, aged, aged);
      writeLeaseMarker(bin);
      // Re-advertising must renew the mtime — without it a sweep between
      // now and the async bind completing treats us as an aged refused
      // marker and deletes the binary we are about to spawn.
      expect(Date.now() - statSync(lease).mtimeMs).toBeLessThan(5_000);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('proceeds through a stale lock left by a dead installer', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      mkdirSync(dirname(dest), { recursive: true });
      const lock = `${dest}.lock`;
      // A leftover node whose holder is gone refuses connections — the
      // installer unlinks it and binds its own. (The legacy plain-file lock
      // is reclaimed by the same probe.)
      writeFileSync(lock, '999999');

      mockMirrors(makeTarball(home, 'fake-agent-binary'));
      const path = await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(readFileSync(path, 'utf-8')).toBe('fake-agent-binary');
      expect(existsSync(lock)).toBe(false);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('reclaims a fresh lock node whose holder is dead', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      mkdirSync(dirname(dest), { recursive: true });
      // Fresh mtime, no listener — connection refusal, not age, proves
      // staleness.
      writeFileSync(`${dest}.lock`, '999999');

      mockMirrors(makeTarball(home, 'fake-agent-binary'));
      const path = await downloadAgentBinary(dest, 'mlx-agent-v0.5.3');
      expect(readFileSync(path, 'utf-8')).toBe('fake-agent-binary');
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('serializes concurrent acquirers: held while owned, reclaimable after release', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const lock = join(home, 'mlx-agent.lock');
      await acquireInstallLock(lock);
      try {
        // A live listener owns the name — a second acquirer can never unlink
        // or bind over it, so it waits out its deadline and refuses.
        await expect(acquireInstallLock(lock, { deadlineMs: 150 })).rejects.toThrow('install lock');
      } finally {
        releaseInstallLock(lock);
      }
      // The name frees on release — the next acquirer binds immediately.
      await acquireInstallLock(lock, { deadlineMs: 2_000 });
      releaseInstallLock(lock);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('reclaims membership markers left behind by crashed holders', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const lock = join(home, 'mlx-agent.lock');
      const dir = lockDirPath(lock).dir;
      mkdirSync(dir, { recursive: true });
      // A dead member's marker and the legacy single-name lock are both
      // reclaimed unconditionally: the owning pid cannot exist.
      writeFileSync(join(dir, 'b-1-999999-0'), '');
      writeFileSync(join(dir, 'm-999999-0'), '');
      writeFileSync(join(dir, 'c-999999-0'), '');
      writeFileSync(lock, '999999');
      await acquireInstallLock(lock, { deadlineMs: 2_000 });
      expect(existsSync(lock)).toBe(false);
      const members = readdirSync(dir);
      expect(members).toHaveLength(1);
      // The surviving marker is our b-<ticket>-<pid>-<seq>-<nonce> socket.
      const parts = members[0]!.split('-');
      expect(parts[0]).toBe('b');
      expect(parts).toHaveLength(5);
      expect(parts[1]!.length > 0 && Number.isInteger(Number(parts[1]))).toBe(true);
      expect(parts[2]).toBe(String(process.pid));
      expect(parts[3]!.length > 0 && Number.isInteger(Number(parts[3]))).toBe(true);
      expect(parts[4]!).toMatch(/^[0-9a-f]{10}$/);
      releaseInstallLock(lock);
      expect(readdirSync(dir)).toEqual([]);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it(
    'orders by bakery ticket, not pid order: an earlier advertiser always blocks us',
    { timeout: 20_000 },
    async () => {
      const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
      const lock = join(home, 'mlx-agent.lock');
      const dir = lockDirPath(lock).dir;
      const servers: Server[] = [];
      // A live member marker must actually hold its endpoint: on unix the
      // marker is a listening socket, on Windows a named pipe plus the
      // marker file — a live pid with a dead endpoint is a recycled pid
      // and gets swept on both.
      const advertise = async (name: string): Promise<void> => {
        const file = join(dir, name);
        const server = createServer((sock) => sock.destroy());
        servers.push(server);
        await new Promise<void>((res, rej) => {
          server.once('error', rej);
          server.listen(markerProbePath(file), res);
        });
        if (process.platform === 'win32') writeFileSync(file, '');
      };
      try {
        mkdirSync(dir, { recursive: true });
        // A member from the previous `m-` protocol — live (our pid), high
        // seq. Under the superseded (pid, seq) ticket order this member
        // sorted "behind" a new acquire with a lower seq, letting a later
        // contender in while it held. Under bakery it maps to ticket 0 —
        // it advertised before any `b-` member — so we MUST queue.
        await advertise(`m-${process.pid}-999`);
        await expect(acquireInstallLock(lock, { deadlineMs: 150 })).rejects.toThrow('install lock');

        // Same for a low bakery ticket under our pid: ticket 2 < whatever we
        // choose next, so the earlier advertiser wins regardless of seq.
        for (const server of servers.splice(0)) {
          server.close();
        }
        rmSync(join(dir, `m-${process.pid}-999`), { force: true });
        await advertise(`b-2-${process.pid}-999`);
        await expect(acquireInstallLock(lock, { deadlineMs: 150 })).rejects.toThrow('install lock');
      } finally {
        for (const server of servers) {
          server.close();
        }
        rmSync(home, { recursive: true, force: true });
      }
    },
  );

  it('sweeps a dead-endpoint member whose pid was recycled by an unrelated process', { timeout: 20_000 }, async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const lock = join(home, 'mlx-agent.lock');
      const dir = lockDirPath(lock).dir;
      mkdirSync(dir, { recursive: true });
      // A bakery marker left by a crashed holder whose pid the OS handed
      // to us: live pid, dead endpoint — and OLD (a fresh refusal is a
      // member mid-bind, so only aged markers get swept). pidAlive alone
      // would pin every acquire behind a lock nobody owns; the refusal
      // plus age is what identifies the recycle.
      const marker = join(dir, `b-1-${process.pid}-0`);
      writeFileSync(marker, '');
      const aged = new Date(Date.now() - 60_000);
      const { utimesSync } = await import('node:fs');
      utimesSync(marker, aged, aged);
      await acquireInstallLock(lock, { deadlineMs: 2_000 });
      releaseInstallLock(lock);
      expect(existsSync(marker)).toBe(false);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it(
    'refuses the grant when our own marker was swept and only higher tickets remain',
    { timeout: 20_000 },
    async () => {
      // A member suspended past the stale bound with an unanswerable
      // endpoint gets its live marker removed; on resume, every() alone
      // can pass over the winner's higher ticket. Runs on Windows too:
      // the recycled-pid probe there is the derived named pipe.
      const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
      const lock = join(home, 'mlx-agent.lock');
      const dir = lockDirPath(lock).dir;
      const servers: Server[] = [];
      const listenAt = async (name: string): Promise<void> => {
        const file = join(dir, name);
        const server = createServer((sock) => sock.destroy());
        servers.push(server);
        await new Promise<void>((res, rej) => {
          server.once('error', rej);
          server.listen(markerProbePath(file), res);
        });
        if (process.platform === 'win32') writeFileSync(file, '');
      };
      try {
        mkdirSync(dir, { recursive: true });
        // An ahead member keeps our acquire polling until the watcher
        // fires; it is swept alongside our marker below.
        const ahead = `b-1-${process.pid}-0`;
        await listenAt(ahead);
        let swapped = false;
        // Simulate the racing sweeper: as soon as our marker exists,
        // delete it plus the ahead member and advertise the winner's
        // higher ticket — the state a suspended-then-resumed contender
        // would find on its next scan.
        const watcher = setInterval(() => {
          if (swapped) return;
          try {
            const ours = readdirSync(dir).find((e) => {
              const parsed = parseLockMarker(e);
              return (
                parsed !== undefined &&
                !parsed.choosing &&
                parsed.member.ticket > 0 &&
                e !== ahead &&
                e !== `b-99-${process.pid}-0`
              );
            });
            if (ours === undefined) return;
            swapped = true;
            rmSync(join(dir, ours), { force: true });
            rmSync(join(dir, ahead), { force: true });
            void listenAt(`b-99-${process.pid}-0`);
          } catch {
            // retry on the next tick
          }
        }, 5);
        try {
          await expect(acquireInstallLock(lock, { deadlineMs: 300 })).rejects.toThrow('install lock');
          expect(swapped).toBe(true);
        } finally {
          clearInterval(watcher);
        }
      } finally {
        for (const server of servers) {
          server.close();
        }
        rmSync(home, { recursive: true, force: true });
      }
    },
  );

  it('keeps a live choose marker in the choosing set even when it is old', { timeout: 20_000 }, async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const lock = join(home, 'mlx-agent.lock');
    const dir = lockDirPath(lock).dir;
    const marker = join(dir, `c-${process.pid}-0`);
    let server: Server | undefined;
    try {
      mkdirSync(dir, { recursive: true });
      // A suspended contender is indistinguishable from a recycled pid
      // by age alone — sweeping its live marker lets a later contender
      // choose the same ticket and enter concurrently, so an OLD but
      // owned marker must keep blocking until it advertises or dies.
      server = createServer((sock) => sock.destroy());
      await new Promise<void>((res, rej) => {
        server!.once('error', rej);
        server!.listen(markerProbePath(marker), res);
      });
      if (process.platform === 'win32') writeFileSync(marker, '');
      try {
        const past = new Date(Date.now() - 60_000);
        utimesSync(marker, past, past);
      } catch {
        // aging is best-effort — some filesystems refuse socket utimes
      }
      await expect(acquireInstallLock(lock, { deadlineMs: 200 })).rejects.toThrow('install lock');
      expect(existsSync(marker)).toBe(true);
    } finally {
      server?.close();
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('sweeps a choose marker whose endpoint refuses — its pid was recycled', { timeout: 20_000 }, async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const lock = join(home, 'mlx-agent.lock');
      const dir = lockDirPath(lock).dir;
      mkdirSync(dir, { recursive: true });
      // A `c-` marker whose endpoint is not listening: a real contender
      // binds one, so a live pid with a dead endpoint is debris fronting
      // a recycled pid. Aged past the mid-bind grace so the sweep applies
      // immediately.
      const marker = join(dir, `c-${process.pid}-0`);
      writeFileSync(marker, '');
      const past = new Date(Date.now() - 60_000);
      utimesSync(marker, past, past);
      await acquireInstallLock(lock, { deadlineMs: 2_000 });
      releaseInstallLock(lock);
      expect(existsSync(marker)).toBe(false);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('reports a vanished mid-probe marker as still choosing so the caller rescans', { timeout: 20_000 }, async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dir = join(home, 'lock.d');
      mkdirSync(dir, { recursive: true });
      // A live-pid c- marker that is NOT a listening socket. The race:
      // readdirSync snapshots it, the probe refuses, and the owner swaps
      // it for a b- member before statSync runs. Dropping it as "absent"
      // would let an acquirer grant on a member list that missed the new
      // b- marker; the scan must instead say "still choosing".
      const marker = join(dir, `c-${process.pid}-0`);
      writeFileSync(marker, '');
      // scanMembers runs its readdirSync synchronously at call time, so
      // deleting right after the call guarantees the marker existed in the
      // snapshot but is gone before the async probes complete — the exact
      // readdir-then-unlink window a real contender's choose→bind swap hits.
      const scanPromise = scanMembers(dir);
      rmSync(marker, { force: true });
      const scan = await scanPromise;
      expect(scan.choosing).toBe(true);
      expect(scan.members).toEqual([]);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('nonced marker names still sweep on a dead pid and parse as contenders', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dir = join(home, 'lock.d');
      mkdirSync(dir, { recursive: true });
      const deadPid = spawnSync(process.execPath, ['-e', '']).pid!;
      const marker = join(dir, `b-3-${deadPid}-7-deadbeef99`);
      writeFileSync(marker, '');
      // A nonce belongs to its dead owner — this name can never be rebound
      // by a live process, so the sweep's unlink-by-name cannot hit a
      // replacement mid-flight. Parsing must still see through the suffix.
      expect(parseLockMarker(`b-3-${deadPid}-7-deadbeef99`)).toMatchObject({
        member: { ticket: 3, pid: deadPid, seq: 7 },
        choosing: false,
      });
      expect(parseLockMarker(`c-${deadPid}-7-deadbeef99`)).toMatchObject({ choosing: true });
      expect(parseLockMarker(`b-3-${deadPid}-7`)).toMatchObject({ member: { ticket: 3 } });
      const scan = await scanMembers(dir);
      expect(existsSync(marker)).toBe(false);
      expect(scan).toEqual({ members: [], choosing: false });
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('sweeps a dead-pid marker without flagging a rescan', { timeout: 20_000 }, async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dir = join(home, 'lock.d');
      mkdirSync(dir, { recursive: true });
      // spawnSync's child is already reaped — its pid is dead by the time
      // the scan reads liveness, so the marker must be gone and absent.
      const deadPid = spawnSync(process.execPath, ['-e', '']).pid!;
      const marker = join(dir, `c-${deadPid}-0`);
      writeFileSync(marker, '');
      const scan = await scanMembers(dir);
      expect(existsSync(marker)).toBe(false);
      expect(scan.choosing).toBe(false);
      expect(scan.members).toEqual([]);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('removeIfUnchanged unlinks only the observed node, never a replacement', () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const file = join(home, 'marker');
      writeFileSync(file, 'stale');
      const baseline = statSync(file);
      expect(removeIfUnchanged(file, baseline)).toBe(true);
      expect(existsSync(file)).toBe(false);

      // The pid-reuse race the sweep guards: a new owner rebinds the same
      // name between observation and unlink. The replacement node is a
      // different inode/mtime — it must survive and force a rescan.
      writeFileSync(file, 'live');
      expect(removeIfUnchanged(file, baseline)).toBe(false);
      expect(readFileSync(file, 'utf8')).toBe('live');

      // An owner refresh (utimes) is also a changed node — do not unlink.
      const liveBaseline = statSync(file);
      utimesSync(file, new Date(), new Date());
      expect(removeIfUnchanged(file, liveBaseline)).toBe(false);
      expect(existsSync(file)).toBe(true);

      // A vanished marker: nothing left to unlink, still stale.
      rmSync(file, { force: true });
      expect(removeIfUnchanged(file, liveBaseline)).toBe(false);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('refuses to install while a live process holds the lock', { timeout: 20_000 }, async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      mkdirSync(dirname(dest), { recursive: true });
      const lock = `${dest}.lock`;
      // The lock is a bound socket: a live holder accepts connections, so
      // even an AGED file must read as genuinely held — the install waits
      // out its deadline and refuses rather than proceeding unlocked.
      await acquireInstallLock(lock);
      try {
        mockMirrors(makeTarball(home, 'fake-agent-binary'));
        await expect(downloadAgentBinary(dest, 'mlx-agent-v0.5.3', process.env, undefined, 150)).rejects.toThrow(
          'install lock',
        );
        // A refused install must not have touched the managed cache.
        expect(existsSync(`${dest}.tag`)).toBe(false);
      } finally {
        releaseInstallLock(lock);
      }
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('rejects a mirror that declares an oversized Content-Length', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      const tar = makeTarball(home, 'fake-agent-binary');
      const sha = createHash('sha256').update(tar).digest('hex');
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        if (u.endsWith('.sha256')) return new Response(sha);
        if (u.endsWith('.tar.gz')) {
          if (u.includes('github.com')) return new Response('nope', { status: 404 });
          // R2 lies: correct bytes, absurd declared size. The cap rejects it
          // before a byte is buffered; GitHub's 404 then fails the install.
          return new Response(new Uint8Array(tar), { headers: { 'content-length': '999999999' } });
        }
        return new Response('nope', { status: 404 });
      });
      await expect(downloadAgentBinary(dest, 'mlx-agent-v0.5.3')).rejects.toThrow('verified download failed');
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('rejects a mirror that streams past the archive byte cap', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      const sha = createHash('sha256').update(makeTarball(home, 'x')).digest('hex');
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        if (u.endsWith('.sha256')) return new Response(sha);
        if (u.endsWith('.tar.gz')) {
          if (u.includes('github.com')) return new Response('nope', { status: 404 });
          // No Content-Length: only the streaming cap can stop this body.
          const body = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(new Uint8Array(300 * 1024 * 1024));
              controller.close();
            },
          });
          return new Response(body);
        }
        return new Response('nope', { status: 404 });
      });
      await expect(downloadAgentBinary(dest, 'mlx-agent-v0.5.3')).rejects.toThrow('verified download failed');
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('an unpinned download falls through to the next candidate when the resolved tag fails to fetch', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      delete process.env[MLX_AGENT_TAG_ENV];
      const dest = managedAgentBinPath(home);
      const tar = makeTarball(home, 'v053');
      const sha = createHash('sha256').update(tar).digest('hex');
      // The R2 pointer names v0.6.0 and its presence probe answers — but the
      // archive 404s when the real download GETs it (assets yanked between
      // resolve and fetch, the race presence probes cannot close). GitHub
      // latest offers v0.5.3, which must carry the launch.
      let badArchiveGets = 0;
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        if (u.endsWith('.sha256')) return new Response(sha);
        if (u.includes('releases/latest')) return new Response(JSON.stringify({ tag_name: 'mlx-agent-v0.5.3' }));
        if (u.endsWith('.tar.gz')) {
          if (u.includes('mlx-agent-v0.6.0')) {
            badArchiveGets += 1;
            return badArchiveGets === 1 ? new Response('probe-ok') : new Response('nope', { status: 404 });
          }
          return new Response(new Uint8Array(tar));
        }
        if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.6.0');
        return new Response('nope', { status: 404 });
      });
      const path = await downloadAgentBinary(dest, undefined, {});
      expect(path).toBe(versioned(home, 'mlx-agent-v0.5.3'));
      expect(readFileSync(path, 'utf-8')).toBe('v053');
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.5.3');
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('a floored walk skips candidates at or below the installed release', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      delete process.env[MLX_AGENT_TAG_ENV];
      const dest = managedAgentBinPath(home);
      const tar = makeTarball(home, 'v060');
      const sha = createHash('sha256').update(tar).digest('hex');
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        if (u.endsWith('.sha256')) return new Response(sha);
        if (u.includes('releases/latest')) return new Response(JSON.stringify({ tag_name: 'mlx-agent-v0.5.3' }));
        if (u.endsWith('.tar.gz')) return new Response(new Uint8Array(tar));
        if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.6.0');
        return new Response('nope', { status: 404 });
      });
      // Candidates v0.6.0 and v0.5.3 — only v0.6.0 beats the v0.5.3 floor;
      // the walk must land there, never on an older complete release.
      const path = await downloadAgentBinary(dest, undefined, {}, 'mlx-agent-v0.5.3');
      expect(path).toBe(versioned(home, 'mlx-agent-v0.6.0'));
      expect(readFileSync(`${dest}.tag`, 'utf-8')).toBe('mlx-agent-v0.6.0');
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('a floored walk fails instead of installing an older candidate', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    try {
      delete process.env[MLX_AGENT_TAG_ENV];
      const dest = managedAgentBinPath(home);
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        if (u.endsWith('.sha256')) return new Response('a'.repeat(64));
        if (u.includes('releases/latest')) return new Response(JSON.stringify({ tag_name: 'mlx-agent-v0.5.3' }));
        if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
        if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.5.3');
        return new Response('nope', { status: 404 });
      });
      // Every candidate is at or below the v0.6.0 floor: the walk refuses
      // to move the pointer backward rather than "updating" to an older tag.
      await expect(downloadAgentBinary(dest, undefined, {}, 'mlx-agent-v0.6.0')).rejects.toThrow(
        'no release newer than mlx-agent-v0.6.0',
      );
      expect(existsSync(`${dest}.tag`)).toBe(false);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it('rejects unsupported host architectures on explicit-tag downloads before hitting the network', async () => {
    const home = mkdtempSync(join(tmpdir(), 'agent-dl-'));
    try {
      const dest = managedAgentBinPath(home);
      await withHostPlatform('darwin', 'x64', async () => {
        await expect(downloadAgentBinary(dest, MLX_AGENT_MIN_RELEASE)).rejects.toThrow(
          `mlx-agent requires Apple Silicon (arm64) on macOS; Intel macOS (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
        );
      });
      await withHostPlatform('linux', 'x64', async () => {
        await expect(downloadAgentBinary(dest, MLX_AGENT_MIN_RELEASE)).rejects.toThrow(
          `mlx-agent requires arm64 on Linux; Linux (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
        );
      });
      expect(fetchSpy).not.toHaveBeenCalled();
      expect(existsSync(dirname(dest))).toBe(false);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });
});

describe('resolveReleaseTag', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;
  let savedTag: string | undefined;
  let restoreArch = () => {};

  /** Any parseable digest — resolution only needs the shape, not the value. */
  const DIGEST = 'a'.repeat(64);

  function githubLatest(tag: string): Response {
    return new Response(JSON.stringify({ tag_name: tag }), { status: 200 });
  }

  beforeEach(() => {
    savedTag = process.env[MLX_AGENT_TAG_ENV];
    delete process.env[MLX_AGENT_TAG_ENV];
    restoreArch = stubSupportedAgentArch();
    fetchSpy = vi.spyOn(globalThis, 'fetch');
  });
  afterEach(() => {
    restoreArch();
    if (savedTag === undefined) delete process.env[MLX_AGENT_TAG_ENV];
    else process.env[MLX_AGENT_TAG_ENV] = savedTag;
    fetchSpy.mockRestore();
  });

  it('accepts a valid R2 latest pointer whose release verifies installable', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      if (u.endsWith('.sha256')) return new Response(DIGEST);
      if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
      if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.6.0');
      return new Response('nope', { status: 404 });
    });
    await expect(resolveReleaseTag()).resolves.toBe('mlx-agent-v0.6.0');
  });

  it('falls through to GitHub latest when the R2 tag has no release assets', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      // R2 names a well-formed, above-minimum tag that never shipped — its
      // checksum 404s, so the mirror's word is not trusted.
      if (u.includes('releases/download/mlx-agent-v9.9.9')) return new Response('nope', { status: 404 });
      if (u.endsWith('.sha256')) return new Response(DIGEST);
      if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
      if (u.includes('dl.portato.si')) return new Response('mlx-agent-v9.9.9');
      return githubLatest('mlx-agent-v0.6.0');
    });
    await expect(resolveReleaseTag()).resolves.toBe('mlx-agent-v0.6.0');
  });

  it('falls through to GitHub when the R2 tag checksum is empty or malformed', async () => {
    for (const bad of ['', 'not-a-digest', '<html>404</html>']) {
      fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
        const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
        // The mirrored tag's checksum sidecar exists but carries no usable
        // digest — a 200 alone must not qualify the release.
        if (u.includes('releases/download/mlx-agent-v9.9.9')) return new Response(bad);
        if (u.endsWith('.sha256')) return new Response(DIGEST);
        if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
        if (u.includes('dl.portato.si')) return new Response('mlx-agent-v9.9.9');
        return githubLatest('mlx-agent-v0.6.0');
      });
      await expect(resolveReleaseTag()).resolves.toBe('mlx-agent-v0.6.0');
    }
  });

  it('falls through to GitHub when the R2 tag archive is missing on both mirrors', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      if (u.endsWith('.sha256')) return new Response(DIGEST);
      // The checksum shipped but no archive did — present-but-undownloadable.
      if (u.includes('mlx-agent-v9.9.9') && u.endsWith('.tar.gz')) return new Response('nope', { status: 404 });
      if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
      if (u.includes('dl.portato.si')) return new Response('mlx-agent-v9.9.9');
      return githubLatest('mlx-agent-v0.6.0');
    });
    await expect(resolveReleaseTag()).resolves.toBe('mlx-agent-v0.6.0');
  });

  it('falls back to the minimum when no discovered tag is installable', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      // Neither mirror can produce a checksum for the tags they name.
      if (u.endsWith('.sha256')) return new Response('nope', { status: 404 });
      if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
      if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.6.0');
      return githubLatest('mlx-agent-v0.6.0');
    });
    await expect(resolveReleaseTag()).resolves.toBe(MLX_AGENT_MIN_RELEASE);
  });

  it('falls through to GitHub when the R2 latest is below the minimum', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      if (u.endsWith('.sha256')) return new Response(DIGEST);
      if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
      if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.1.0');
      return githubLatest('mlx-agent-v0.6.0');
    });
    await expect(resolveReleaseTag()).resolves.toBe('mlx-agent-v0.6.0');
  });

  it('falls through to GitHub when the R2 latest pointer streams past the byte cap', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      if (u.endsWith('.sha256')) return new Response(DIGEST);
      if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
      if (u.includes('github.com')) return githubLatest('mlx-agent-v0.6.0');
      // A hostile R2 streams an unbounded body before the tag can be read;
      // the cap rejects it instead of buffering it all.
      return new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(new Uint8Array(8 * 1024 * 1024));
            controller.close();
          },
        }),
      );
    });
    expect(await resolveReleaseTag()).toBe('mlx-agent-v0.6.0');
  });

  it('prefers the newer GitHub latest over a lagging but installable R2 pointer', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      if (u.endsWith('.sha256')) return new Response(DIGEST);
      if (u.endsWith('.tar.gz')) return new Response('archive-bytes');
      // Mirror order is not version order: R2 still names the older v0.5.3
      // while GitHub's latest is v0.6.0 — the newest verified tag must win.
      if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.5.3');
      return githubLatest('mlx-agent-v0.6.0');
    });
    await expect(resolveReleaseTag()).resolves.toBe('mlx-agent-v0.6.0');
  });

  it('falls back to the minimum when every discovered tag is below it', async () => {
    fetchSpy.mockImplementation(async (url: RequestInfo | URL) => {
      const u = url instanceof URL ? url.href : typeof url === 'string' ? url : url.url;
      if (u.includes('dl.portato.si')) return new Response('mlx-agent-v0.1.0');
      return githubLatest('mlx-agent-v0.1.0');
    });
    await expect(resolveReleaseTag()).resolves.toBe(MLX_AGENT_MIN_RELEASE);
  });

  it('rejects a pinned tag below the minimum instead of downloading a stale cache', async () => {
    for (const tag of ['mlx-agent-v0.1.0', 'mlx-agent-v0.4.2', 'mlx-agent-v0.5.2']) {
      process.env[MLX_AGENT_TAG_ENV] = tag;
      await expect(resolveReleaseTag()).rejects.toThrow(MLX_AGENT_TAG_ENV);
    }
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('rejects a malformed pinned tag instead of looping the download', async () => {
    for (const bad of [
      'v0.3.0',
      'mlx-agent-latest',
      'mlx-agent-v0.3',
      // semver.parse normalizes 'v0.3.0' and ' 0.3.0' to 0.3.0 — the pin is
      // used literally, so only the canonical form may pass.
      'mlx-agent-vv0.3.0',
      'mlx-agent-v 0.3.0',
    ]) {
      process.env[MLX_AGENT_TAG_ENV] = bad;
      await expect(resolveReleaseTag()).rejects.toThrow(MLX_AGENT_TAG_ENV);
    }
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('honors a pinned tag at or above the minimum', async () => {
    process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.9.0';
    await expect(resolveReleaseTag()).resolves.toBe('mlx-agent-v0.9.0');
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('rejects Intel macOS before hitting the network, even when pinned', async () => {
    await withHostPlatform('darwin', 'x64', async () => {
      await expect(resolveReleaseTag()).rejects.toThrow(
        `mlx-agent requires Apple Silicon (arm64) on macOS; Intel macOS (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
      );
      process.env[MLX_AGENT_TAG_ENV] = MLX_AGENT_MIN_RELEASE;
      await expect(resolveReleaseTag()).rejects.toThrow(
        `mlx-agent requires Apple Silicon (arm64) on macOS; Intel macOS (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
      );
      expect(fetchSpy).not.toHaveBeenCalled();
    });
  });

  it('rejects Linux x64 before hitting the network, even when pinned', async () => {
    await withHostPlatform('linux', 'x64', async () => {
      await expect(resolveReleaseTag()).rejects.toThrow(
        `mlx-agent requires arm64 on Linux; Linux (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
      );
      process.env[MLX_AGENT_TAG_ENV] = MLX_AGENT_MIN_RELEASE;
      await expect(resolveReleaseTag()).rejects.toThrow(
        `mlx-agent requires arm64 on Linux; Linux (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
      );
      expect(fetchSpy).not.toHaveBeenCalled();
    });
  });
});

describe('agentAssetName', () => {
  it('maps supported platforms to their release archive names and rejects unsupported hosts', () => {
    expect(agentAssetName('mlx-agent-v0.5.3', 'darwin', 'arm64')).toBe(
      'mlx-agent-mlx-agent-v0.5.3-macos-aarch64.tar.gz',
    );
    expect(agentAssetName('mlx-agent-v0.5.3', 'linux', 'arm64')).toBe(
      'mlx-agent-mlx-agent-v0.5.3-linux-musl-aarch64.tar.gz',
    );
    expect(agentAssetName('mlx-agent-v0.5.3', 'win32', 'x64')).toBe('mlx-agent-mlx-agent-v0.5.3-windows-x86_64.tar.gz');
    expect(agentAssetName('mlx-agent-v0.5.3', 'win32', 'arm64')).toBe(
      'mlx-agent-mlx-agent-v0.5.3-windows-aarch64.tar.gz',
    );
    expect(() => agentAssetName('mlx-agent-v0.5.3', 'darwin', 'x64')).toThrow(
      `mlx-agent requires Apple Silicon (arm64) on macOS; Intel macOS (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
    );
    expect(() => agentAssetName('mlx-agent-v0.5.3', 'linux', 'x64')).toThrow(
      `mlx-agent requires arm64 on Linux; Linux (x64) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
    );
    expect(() => agentAssetName('mlx-agent-v0.5.3', 'freebsd', 'x64')).toThrow(
      `mlx-agent does not support freebsd (x64) starting with ${MLX_AGENT_MIN_RELEASE}.`,
    );
  });
});

describe('agentUpdateStatus', () => {
  it('reports updateAvailable when latest is newer than the managed tag', async () => {
    const s = await agentUpdateStatus({
      probe: status(),
      resolveTag: async () => 'mlx-agent-v0.5.3',
      managedPath: '/m/mlx-agent',
    });
    expect(s).toMatchObject({
      current: 'mlx-agent-v0.2.0',
      latest: 'mlx-agent-v0.5.3',
      updateAvailable: true,
      managedPath: '/m/mlx-agent',
      pinned: 'managed',
    });
  });

  it('reports up-to-date when managed matches latest', async () => {
    const s = await agentUpdateStatus({
      probe: status({ managedTag: 'mlx-agent-v0.5.3', effectiveTag: 'mlx-agent-v0.5.3' }),
      resolveTag: async () => 'mlx-agent-v0.5.3',
    });
    expect(s.updateAvailable).toBe(false);
  });

  it('treats an unstamped/missing install as updatable', async () => {
    const s = await agentUpdateStatus({
      probe: status({ source: 'none', path: undefined, managedTag: undefined, effectiveTag: undefined }),
      resolveTag: async () => 'mlx-agent-v0.5.3',
    });
    expect(s.current).toBeNull();
    expect(s.updateAvailable).toBe(true);
  });

  it('requests the pinned tag when a different release is cached', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'agent-pin-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.5.3';
    try {
      const managed = join(dir, 'mlx-agent');
      // Cache holds the newer v0.6.0, but the pin wants exactly v0.5.3 —
      // an exact pin makes that an update (downgrade included).
      const s = await agentUpdateStatus({
        probe: status({ managedTag: 'mlx-agent-v0.6.0', effectiveTag: 'mlx-agent-v0.6.0' }),
        resolveTag: async () => 'mlx-agent-v0.5.3',
        managedPath: managed,
      });
      expect(s.latest).toBe('mlx-agent-v0.5.3');
      expect(s.updateAvailable).toBe(true);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('is satisfied when the pinned release is already cached', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'agent-pin-'));
    const saved = process.env[MLX_AGENT_TAG_ENV];
    process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.5.3';
    try {
      const managed = join(dir, 'mlx-agent');
      const exe = process.platform === 'win32' ? '.exe' : '';
      writeFileSync(join(dir, `mlx-agent-v0.5.3${exe}`), 'v053');
      const s = await agentUpdateStatus({
        probe: status({ managedTag: 'mlx-agent-v0.6.0', effectiveTag: 'mlx-agent-v0.5.3' }),
        resolveTag: async () => 'mlx-agent-v0.5.3',
        managedPath: managed,
      });
      expect(s.updateAvailable).toBe(false);
    } finally {
      if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
      else process.env[MLX_AGENT_TAG_ENV] = saved;
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('applyAgentUpdate', () => {
  it('downloads into the managed path when newer and reports the new current', async () => {
    const download = vi.fn(async (dest: string, tag?: string) => {
      writeFileSync(`${dest}.tag`, tag ?? 'unpinned');
      return dest;
    });
    const dir = mkdtempSync(join(tmpdir(), 'agent-update-'));
    try {
      const managed = join(dir, 'mlx-agent');
      const { status: s, downloaded } = await applyAgentUpdate({
        probe: status(),
        resolveTag: async () => 'mlx-agent-v0.5.3',
        managedPath: managed,
        download,
      });
      expect(download).toHaveBeenCalledWith(managed, 'mlx-agent-v0.5.3');
      expect(downloaded).toBe(true);
      expect(s.current).toBe('mlx-agent-v0.5.3');
      expect(s.updateAvailable).toBe(false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('skips the download when already current', async () => {
    const download = vi.fn(async () => '/m/mlx-agent');
    const { downloaded } = await applyAgentUpdate({
      probe: status({ managedTag: 'mlx-agent-v0.5.3', effectiveTag: 'mlx-agent-v0.5.3' }),
      resolveTag: async () => 'mlx-agent-v0.5.3',
      download,
    });
    expect(downloaded).toBe(false);
    expect(download).not.toHaveBeenCalled();
  });

  it('retries the candidate walk when the latest tag cannot be fetched', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'agent-update-'));
    try {
      const managed = join(dir, 'mlx-agent');
      const download = vi.fn(async (dest: string, tag?: string) => {
        if (tag !== undefined) throw new Error('archive vanished between resolve and fetch');
        // The fallback (undefined = candidate walk) lands the older release.
        writeFileSync(`${dest}.tag`, 'mlx-agent-v0.2.0');
        return join(dir, 'mlx-agent-v0.2.0');
      });
      const { status: s, downloaded } = await applyAgentUpdate({
        probe: status({ managedTag: undefined, effectiveTag: undefined, source: 'none', path: undefined }),
        resolveTag: async () => 'mlx-agent-v0.5.3',
        managedPath: managed,
        download,
      });
      expect(downloaded).toBe(true);
      expect(download).toHaveBeenNthCalledWith(1, managed, 'mlx-agent-v0.5.3');
      expect(download).toHaveBeenNthCalledWith(2, managed, undefined, undefined);
      // current reports the ACTUALLY installed tag, not the requested one —
      // and the update must still read as available: the installed release
      // trails latest, so callers must not claim "updated to latest".
      expect(s.current).toBe('mlx-agent-v0.2.0');
      expect(s.latest).toBe('mlx-agent-v0.5.3');
      expect(s.updateAvailable).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('floors the fallback walk at the installed release so it cannot downgrade', async () => {
    const download = vi.fn(async (dest: string, tag?: string) => {
      if (tag !== undefined) throw new Error('latest archive corrupt');
      return dest;
    });
    const dir = mkdtempSync(join(tmpdir(), 'agent-update-'));
    try {
      const managed = join(dir, 'mlx-agent');
      // Managed v0.6.0 with v0.7.0 latest whose fetch fails: the candidate
      // walk may offer v0.5.3/v0.2.0, but anything at or below the install
      // is a downgrade — the floor must reach the downloader.
      const { status: s } = await applyAgentUpdate({
        probe: status({ managedTag: 'mlx-agent-v0.6.0', effectiveTag: 'mlx-agent-v0.6.0' }),
        resolveTag: async () => 'mlx-agent-v0.7.0',
        managedPath: managed,
        download,
      });
      expect(download).toHaveBeenNthCalledWith(2, managed, undefined, 'mlx-agent-v0.6.0');
      // A pinned install whose managed cache is NEWER than the pin still
      // floors at the cache tag — unpinning must not expose a downgrade.
      const pinnedDownload = vi.fn(async (dest: string, tag?: string) => {
        if (tag !== undefined) throw new Error('latest archive corrupt');
        return dest;
      });
      const saved = process.env[MLX_AGENT_TAG_ENV];
      try {
        // A pin naming an uninstalled tag keeps the update eligible; the
        // floor is still the managed cache's v0.6.0, not the pin.
        process.env[MLX_AGENT_TAG_ENV] = 'mlx-agent-v0.8.0';
        await applyAgentUpdate({
          probe: status({ managedTag: 'mlx-agent-v0.6.0', effectiveTag: 'mlx-agent-v0.5.3' }),
          resolveTag: async () => 'mlx-agent-v0.7.0',
          managedPath: managed,
          download: pinnedDownload,
        });
        expect(pinnedDownload).toHaveBeenNthCalledWith(2, managed, undefined, 'mlx-agent-v0.6.0');
      } finally {
        if (saved === undefined) delete process.env[MLX_AGENT_TAG_ENV];
        else process.env[MLX_AGENT_TAG_ENV] = saved;
      }
      expect(s.newestInstalled).toBe('mlx-agent-v0.6.0');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('agentTagFromBinPath', () => {
  it('reads the release tag back from a versioned install path', () => {
    expect(agentTagFromBinPath('/cache/mlx-agent-v1.2.3')).toBe('mlx-agent-v1.2.3');
    expect(agentTagFromBinPath('/cache/mlx-agent-v1.2.3.exe')).toBe('mlx-agent-v1.2.3');
    expect(agentTagFromBinPath('/cache/mlx-agent')).toBeUndefined();
    expect(agentTagFromBinPath('/cache/not-a-tag.bin')).toBeUndefined();
  });
});

describe('mlx agent update (run)', () => {
  let savedExitCode: typeof process.exitCode;
  let log: ReturnType<typeof vi.spyOn>;
  let warn: ReturnType<typeof vi.spyOn>;
  let err: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    savedExitCode = process.exitCode;
    process.exitCode = 0;
    log = vi.spyOn(console, 'log').mockImplementation(() => {});
    warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    err = vi.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(() => {
    process.exitCode = savedExitCode;
    vi.restoreAllMocks();
  });

  it('update --check prints the status JSON and does not download', async () => {
    const updateStatus = vi.fn(async () => ({
      current: 'mlx-agent-v0.2.0',
      latest: 'mlx-agent-v0.5.3',
      updateAvailable: true,
      managedPath: '/m/mlx-agent',
      pinned: 'managed' as const,
      newestInstalled: 'mlx-agent-v0.2.0',
    }));
    const applyUpdate = vi.fn();
    await run(['update', '--check'], { updateStatus, applyUpdate });
    expect(updateStatus).toHaveBeenCalledOnce();
    expect(applyUpdate).not.toHaveBeenCalled();
    expect(JSON.parse(log.mock.calls[0]![0] as string)).toMatchObject({ latest: 'mlx-agent-v0.5.3' });
    expect(process.exitCode).toBe(0);
  });

  it('update downloads and reports the new tag', async () => {
    const applyUpdate = vi.fn(async () => ({
      downloaded: true,
      status: {
        current: 'mlx-agent-v0.5.3',
        latest: 'mlx-agent-v0.5.3',
        updateAvailable: false,
        managedPath: '/m/mlx-agent',
        pinned: 'managed' as const,
        newestInstalled: null,
      },
    }));
    await run(['update'], { applyUpdate });
    expect(log).toHaveBeenCalledWith(expect.stringContaining('updated to mlx-agent-v0.5.3'));
    expect(process.exitCode).toBe(0);
  });

  it('update reports the installed tag and warns when a fallback lands below latest', async () => {
    const applyUpdate = vi.fn(async () => ({
      downloaded: true,
      status: {
        current: 'mlx-agent-v0.2.0',
        latest: 'mlx-agent-v0.5.3',
        updateAvailable: true,
        managedPath: '/m/mlx-agent',
        pinned: 'managed' as const,
        newestInstalled: null,
      },
    }));
    await run(['update'], { applyUpdate });
    expect(log).toHaveBeenCalledWith(expect.stringContaining('updated to mlx-agent-v0.2.0'));
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('mlx-agent-v0.5.3'));
    expect(process.exitCode).toBe(0);
  });

  it('update ends a piped run with the status JSON the desktop tray parses', async () => {
    // The desktop's parse takes the LAST JSON stdout line — a fallback
    // install below latest must surface updateAvailable there, not just
    // in the human warning.
    const applyUpdate = vi.fn(async () => ({
      downloaded: true,
      status: {
        current: 'mlx-agent-v0.2.0',
        latest: 'mlx-agent-v0.5.3',
        updateAvailable: true,
        managedPath: '/m/mlx-agent',
        pinned: 'managed' as const,
        newestInstalled: null,
      },
    }));
    const isTTY = Object.getOwnPropertyDescriptor(process.stdout, 'isTTY');
    Object.defineProperty(process.stdout, 'isTTY', { value: false, configurable: true });
    try {
      await run(['update'], { applyUpdate });
    } finally {
      if (isTTY !== undefined) Object.defineProperty(process.stdout, 'isTTY', isTTY);
      else delete (process.stdout as { isTTY?: boolean }).isTTY;
    }
    const last = log.mock.calls.at(-1)![0] as string;
    expect(JSON.parse(last)).toMatchObject({
      current: 'mlx-agent-v0.2.0',
      latest: 'mlx-agent-v0.5.3',
      updateAvailable: true,
    });
  });

  it('update on a pinned env install warns that the pin shadows the download', async () => {
    const applyUpdate = vi.fn(async () => ({
      downloaded: true,
      status: {
        current: 'mlx-agent-v0.5.3',
        latest: 'mlx-agent-v0.5.3',
        updateAvailable: false,
        managedPath: '/m/mlx-agent',
        pinned: 'env' as const,
        newestInstalled: null,
      },
    }));
    await run(['update'], { applyUpdate });
    expect(warn).toHaveBeenCalledWith(expect.stringContaining(MLX_AGENT_BIN_ENV));
  });

  it('update failures exit non-zero with the reason', async () => {
    const applyUpdate = vi.fn(async () => {
      throw new Error('checksum mismatch');
    });
    await run(['update'], { applyUpdate });
    expect(err).toHaveBeenCalledWith(expect.stringContaining('checksum mismatch'));
    expect(process.exitCode).toBe(1);
  });

  it('update --help prints usage without touching the network', async () => {
    const applyUpdate = vi.fn();
    await run(['update', '--help'], { applyUpdate });
    expect(log).toHaveBeenCalledWith(expect.stringContaining('Usage: mlx agent update'));
    expect(applyUpdate).not.toHaveBeenCalled();
  });
});

/**
 * `needsServer` is the CALLER's routing decision: `scanAgentArgs` walks argv
 * value-aware, so a `--help`/`--version` token sitting in another option's
 * value slot stays data. The launcher must honor `opts.needsServer` verbatim
 * — a raw `argv.includes('--help')` rescan here would starve turns like
 * `--system-prompt-override --help` of the inference host.
 */
describe('launchGrokAgent server gating', () => {
  let root: string;
  let health: ReturnType<typeof createHttpServer>;
  /** `/health` body; an authenticated poll is the preload wait, the bare one the readiness probe. */
  let healthBody: (authorized: boolean) => unknown;
  let serveBase: string;
  let savedAgentBin: string | undefined;
  let savedAgentTag: string | undefined;

  const persistPagedCache = { byDefault: true };
  const serveKills: ReturnType<typeof vi.fn>[] = [];
  const spawnServe = vi.fn((_argv: string[], _so: SpawnOptions) => {
    const kill = vi.fn();
    serveKills.push(kill);
    const child = Object.assign(new EventEmitter(), {
      stdout: new PassThrough(),
      kill,
    });
    child.stdout.end(`listening on ${serveBase}\n`);
    return child as unknown as ChildProcess;
  });

  function spawnAgent(_bin: string, _argv: string[], so: SpawnOptions): ChildProcess {
    spawnAgent.envs.push(so.env ?? {});
    const agent = Object.assign(new EventEmitter(), { kill: vi.fn() }) as unknown as ChildProcess;
    queueMicrotask(() => agent.emit('exit', 0));
    return agent;
  }
  spawnAgent.envs = [] as NodeJS.ProcessEnv[];

  beforeEach(async () => {
    root = mkdtempSync(join(tmpdir(), 'launch-grok-'));
    const bin = join(root, 'mlx-agent');
    writeFileSync(bin, 'x');
    savedAgentBin = process.env[MLX_AGENT_BIN_ENV];
    savedAgentTag = process.env[MLX_AGENT_TAG_ENV];
    process.env[MLX_AGENT_BIN_ENV] = bin;
    delete process.env[MLX_AGENT_TAG_ENV];
    healthBody = () => ({ status: 'ok', models: { resident: ['qwen-local'] }, lastLoad: null });
    health = createHttpServer((req, res) => {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify(healthBody(req.headers.authorization?.startsWith('Bearer ') === true)));
    });
    await new Promise<void>((resolvePromise) => health.listen(0, '127.0.0.1', resolvePromise));
    serveBase = `http://127.0.0.1:${(health.address() as AddressInfo).port}`;
    spawnServe.mockClear();
    serveKills.length = 0;
    spawnAgent.envs.length = 0;
  });

  afterEach(async () => {
    if (savedAgentBin === undefined) delete process.env[MLX_AGENT_BIN_ENV];
    else process.env[MLX_AGENT_BIN_ENV] = savedAgentBin;
    if (savedAgentTag === undefined) delete process.env[MLX_AGENT_TAG_ENV];
    else process.env[MLX_AGENT_TAG_ENV] = savedAgentTag;
    await new Promise<void>((resolvePromise) => health.close(() => resolvePromise()));
    rmSync(root, { recursive: true, force: true });
  });

  it('serves on an unset needsServer even when argv contains a --help-looking token', async () => {
    const code = await launchGrokAgent({
      argv: ['--system-prompt-override', '--help', '-p', 'hi'],
      spawnServe,
      spawnAgent,
      persistPagedCache,
    });
    expect(code).toBe(0);
    expect(spawnServe).toHaveBeenCalledOnce();
    expect(spawnAgent.envs[0]!.GROK_MODELS_BASE_URL).toBe(`${serveBase}/v1`);
  });

  // Splash `_reach_loopback_directly`. Mutation: spawn grok with the bare env → red.
  it('exempts loopback from an inherited proxy in the grok environment', async () => {
    const saved = {
      HTTP_PROXY: process.env.HTTP_PROXY,
      NO_PROXY: process.env.NO_PROXY,
      no_proxy: process.env.no_proxy,
    };
    process.env.HTTP_PROXY = 'http://proxy.example:3128';
    process.env.NO_PROXY = 'corp.example';
    delete process.env.no_proxy;
    try {
      await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
    } finally {
      for (const [name, value] of Object.entries(saved)) {
        if (value === undefined) delete process.env[name];
        else process.env[name] = value;
      }
    }
    expect(spawnAgent.envs[0]!.NO_PROXY).toBe('corp.example,127.0.0.1,localhost,::1');
    expect(spawnAgent.envs[0]!.no_proxy).toBe('corp.example,127.0.0.1,localhost,::1');
  });

  it('skips the server only when the caller sets needsServer: false', async () => {
    const code = await launchGrokAgent({
      argv: ['--version'],
      needsServer: false,
      spawnServe,
      spawnAgent,
    });
    expect(code).toBe(0);
    expect(spawnServe).not.toHaveBeenCalled();
    expect(spawnAgent.envs[0]!.GROK_MODELS_BASE_URL).toBeUndefined();
  });

  /** Runs `body` with these `process.env` values (undefined: unset), then puts the old ones back. */
  async function withEnv(values: Record<string, string | undefined>, body: () => Promise<void>): Promise<void> {
    const saved = Object.fromEntries(Object.keys(values).map((name) => [name, process.env[name]]));
    const put = (from: Record<string, string | undefined>): void => {
      for (const [name, value] of Object.entries(from)) {
        if (value === undefined) delete process.env[name];
        else process.env[name] = value;
      }
    };
    put(values);
    try {
      await body();
    } finally {
      put(saved);
    }
  }

  // Mutations: GROK_HOME left to the inherited value (grok-build's home), or GROK_AUTH_PATH / GROK_CONFIG_PATH passed
  // through → red.
  it("gives the agent its own home and none of grok-build's files, with or without a server", async () => {
    const agentHome = join(root, 'agent-home');
    await withEnv(
      {
        MLX_AGENT_HOME: agentHome,
        GROK_HOME: join(root, '.grok'),
        GROK_AUTH_PATH: join(root, '.grok', 'auth.json'),
        GROK_CONFIG_PATH: join(root, '.grok', 'config.toml'),
      },
      async () => {
        await launchGrokAgent({ argv: ['--version'], needsServer: false, spawnServe, spawnAgent });
        await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
      },
    );
    expect(spawnAgent.envs).toHaveLength(2);
    for (const env of spawnAgent.envs) {
      expect(env.GROK_HOME).toBe(agentHome);
      expect(env).not.toHaveProperty('GROK_AUTH_PATH');
      expect(env).not.toHaveProperty('GROK_CONFIG_PATH');
    }
  });

  // Mutations: `=` for `??=` (the user's own number is overwritten), the cap dropped, or the cap set with no server of ours → red.
  it('caps the loopback connect attempts at 3 for the served endpoint only; a value the user exported wins', async () => {
    await withEnv({ GROK_LOOPBACK_CONNECT_MAX_ATTEMPTS: undefined }, async () => {
      await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
      await launchGrokAgent({ argv: ['--version'], needsServer: false, spawnServe, spawnAgent });
    });
    await withEnv({ GROK_LOOPBACK_CONNECT_MAX_ATTEMPTS: '9' }, async () => {
      await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
    });
    expect(spawnAgent.envs.map((env) => env.GROK_LOOPBACK_CONNECT_MAX_ATTEMPTS)).toEqual(['3', undefined, '9']);
  });

  it('passes the auth token as one --auth-token=<tok> arg so a leading dash still parses', async () => {
    await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
    const serveArgv: string[] = spawnServe.mock.calls[0]![0];
    const tokenArg = serveArgv.find((a) => a.startsWith('--auth-token'));
    expect(tokenArg).toMatch(/^--auth-token=.+/);
    const token = tokenArg!.slice('--auth-token='.length);
    expect(parseServeArgs(serveArgv.slice(2)).authToken).toBe(token);
    expect(parseServeArgs(['--port', '0', '--auth-token=-dashFirst']).authToken).toBe('-dashFirst');
  });

  it('asks the spawned serve to preload the chosen model', async () => {
    await launchGrokAgent({
      argv: ['-m', 'qwen-local'],
      preloadModel: 'qwen-local',
      spawnServe,
      spawnAgent,
      persistPagedCache,
    });
    const serveArgv = spawnServe.mock.calls[0]![0];
    expect(serveArgv.slice(serveArgv.indexOf('--preload'))).toEqual(['--preload', 'qwen-local']);

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent, persistPagedCache });
    expect(spawnServe.mock.calls[0]![0]).not.toContain('--preload');
  });

  describe('the paged KV disk cache of the spawned serve', () => {
    const PERSIST_ENV = 'MLX_PERSIST_PAGED_CACHE';
    let savedPersist: string | undefined;
    beforeEach(() => {
      savedPersist = process.env[PERSIST_ENV];
      delete process.env[PERSIST_ENV];
    });
    afterEach(() => {
      if (savedPersist === undefined) delete process.env[PERSIST_ENV];
      else process.env[PERSIST_ENV] = savedPersist;
    });

    /** `mlx agent <argv>` from the argv scan to the spawned serve's own parse of its argv. */
    async function serveDiskCache(argv: string[]): Promise<boolean | undefined> {
      spawnServe.mockClear();
      await run(argv, {
        resolveModelsDir: (explicit) => explicit ?? '/fake/models',
        discoverModels: () => Promise.resolve([{ name: 'qwen-local' }]),
        readPersistedDefault: () => undefined,
        launch: (opts) => launchGrokAgent({ ...opts, spawnServe, spawnAgent }),
      });
      expect(spawnServe).toHaveBeenCalledOnce();
      return parseServeArgs(spawnServe.mock.calls[0]![0].slice(2)).persistPagedCache;
    }

    it('mlx agent keeps the disk cache on', async () => {
      expect(await serveDiskCache(['-p', 'hi'])).toBe(true);
    });

    it('mlx agent --no-persist-cache turns the disk cache off', async () => {
      expect(await serveDiskCache(['--no-persist-cache', '-p', 'hi'])).toBe(false);
    });

    it('mlx agent asks the spawned serve to capture the whole prompt', async () => {
      await serveDiskCache(['-p', 'hi']);
      const serveArgv: string[] = spawnServe.mock.calls[0]![0];
      expect(parseServeArgs(serveArgv.slice(2)).persistWholePrompt).toBe(true);
    });

    it('MLX_PERSIST_PAGED_CACHE turns it off without the flag, and the flag beats the env', async () => {
      process.env[PERSIST_ENV] = '0';
      expect(await serveDiskCache(['-p', 'hi'])).toBe(false);
      process.env[PERSIST_ENV] = '1';
      expect(await serveDiskCache(['--no-persist-cache', '-p', 'hi'])).toBe(false);
    });
  });

  // Mutation: drop the `--kv-format` pair from the serve argv → red.
  it('hands --kv-format to the spawned serve', async () => {
    await launchGrokAgent({ argv: ['-c'], kvFormat: 'bf16', spawnServe, spawnAgent, persistPagedCache });
    const serveArgv: string[] = spawnServe.mock.calls[0]![0];
    expect(serveArgv.slice(-2)).toEqual(['--kv-format', 'bf16']);
    expect(parseServeArgs(serveArgv.slice(2)).kvFormat).toBe('bf16');

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent, persistPagedCache });
    expect(spawnServe.mock.calls[0]![0]).not.toContain('--kv-format');
  });

  it('hands the SSD state tier flags to the spawned serve', async () => {
    await launchGrokAgent({ argv: ['-c'], cacheDisk: '0', spawnServe, spawnAgent });
    const offArgv: string[] = spawnServe.mock.calls[0]![0];
    expect(offArgv.slice(-2)).toEqual(['--max-cache-disk', '0']);
    expect(parseServeArgs(offArgv.slice(2), {}).cacheDisk).toBe('0');

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], cacheDir: '/c', spawnServe, spawnAgent });
    const dirArgv: string[] = spawnServe.mock.calls[0]![0];
    expect(dirArgv.slice(-1)).toEqual(['--cache-dir=/c']);
    expect(parseServeArgs(dirArgv.slice(2), {})).toMatchObject({ cacheDisk: 'auto', cacheDir: '/c' });

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent });
    const plainArgv: string[] = spawnServe.mock.calls[0]![0];
    expect(plainArgv).not.toContain('--max-cache-disk');
    expect(plainArgv.some((arg) => arg.startsWith('--cache-dir'))).toBe(false);
  });

  // Mutation TPG1: grok-build passes no persist flag to the spawned serve → red.
  it('hands the resolved paged KV disk cache switch to the spawned serve, on by default', async () => {
    const flagOf = (argv: string[]): boolean | undefined => parseServeArgs(argv.slice(2), {}).persistPagedCache;
    const previous = process.env.MLX_PERSIST_PAGED_CACHE;
    try {
      delete process.env.MLX_PERSIST_PAGED_CACHE;
      await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent });
      expect(spawnServe.mock.calls[0]![0]).toContain('--persist-cache');
      expect(flagOf(spawnServe.mock.calls[0]![0])).toBe(true);

      spawnServe.mockClear();
      await launchGrokAgent({
        argv: ['-c'],
        persistPagedCache: { flag: false, byDefault: true },
        spawnServe,
        spawnAgent,
      });
      expect(spawnServe.mock.calls[0]![0]).toContain('--no-persist-cache');
      expect(flagOf(spawnServe.mock.calls[0]![0])).toBe(false);

      spawnServe.mockClear();
      process.env.MLX_PERSIST_PAGED_CACHE = '0';
      await launchGrokAgent({ argv: ['-c'], persistPagedCache: { byDefault: true }, spawnServe, spawnAgent });
      expect(flagOf(spawnServe.mock.calls[0]![0])).toBe(false);
    } finally {
      if (previous === undefined) delete process.env.MLX_PERSIST_PAGED_CACHE;
      else process.env.MLX_PERSIST_PAGED_CACHE = previous;
    }
  });

  // Mutation: drop the `--max-memory` pair from the serve argv → red.
  it('hands --max-memory to the spawned serve as bytes', async () => {
    await launchGrokAgent({ argv: ['-c'], maxMemoryBytes: 30_064_771_072, spawnServe, spawnAgent, persistPagedCache });
    const serveArgv: string[] = spawnServe.mock.calls[0]![0];
    expect(serveArgv.slice(-2)).toEqual(['--max-memory', '30064771072']);
    expect(parseServeArgs(serveArgv.slice(2)).maxMemoryBytes).toBe(30_064_771_072);

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent, persistPagedCache });
    expect(spawnServe.mock.calls[0]![0]).not.toContain('--max-memory');
  });

  // Mutation: drop the `--max-context` pair from the serve argv → red.
  it('hands --max-context to the spawned serve as tokens', async () => {
    await launchGrokAgent({ argv: ['-c'], maxContextTokens: 102_400, spawnServe, spawnAgent, persistPagedCache });
    const serveArgv: string[] = spawnServe.mock.calls[0]![0];
    expect(serveArgv.slice(-2)).toEqual(['--max-context', '102400']);
    expect(parseServeArgs(serveArgv.slice(2)).maxContextTokens).toBe(102_400);

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent, persistPagedCache });
    expect(spawnServe.mock.calls[0]![0]).not.toContain('--max-context');
  });

  // The server `mlx agent` starts runs agents. Mutation: drop the budget pair from the serve argv → red.
  it('hands the agent hosts thinking budget, cycle guard and end text to the spawned serve', async () => {
    await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent, persistPagedCache });
    const serveArgv: string[] = spawnServe.mock.calls[0]![0];
    const args = parseServeArgs(serveArgv.slice(2));
    expect(args.thinkingTokenBudget).toBe(AGENT_HOST_THINKING.tokenBudget);
    expect(args.thinkingCycleGuard).toBe(true);
    expect(args.thinkingEndText).toBe(AGENT_HOST_THINKING.endText);
    expect(args.thinkingLevels).toBe(true);
  });

  // Mutation: drop the `--idle-release` pair from the serve argv → red.
  it('hands --idle-release to the spawned serve as Splash spells it', async () => {
    await launchGrokAgent({ argv: ['-c'], idleReleaseSeconds: 1800, spawnServe, spawnAgent, persistPagedCache });
    const serveArgv: string[] = spawnServe.mock.calls[0]![0];
    expect(serveArgv.slice(-2)).toEqual(['--idle-release', '1800']);
    expect(parseServeArgs(serveArgv.slice(2)).idleReleaseSeconds).toBe(1800);

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], idleReleaseSeconds: Infinity, spawnServe, spawnAgent, persistPagedCache });
    expect(spawnServe.mock.calls[0]![0].slice(-2)).toEqual(['--idle-release', 'off']);

    spawnServe.mockClear();
    await launchGrokAgent({ argv: ['-c'], spawnServe, spawnAgent, persistPagedCache });
    expect(spawnServe.mock.calls[0]![0]).not.toContain('--idle-release');
  });

  it('turns off the xAI media tools a served launch cannot answer, keeping a user override', async () => {
    const mediaEnv = ['GROK_IMAGE_GEN', 'GROK_IMAGE_EDIT', 'GROK_VIDEO_GEN'] as const;
    const saved = mediaEnv.map((name) => process.env[name]);
    try {
      for (const name of mediaEnv) delete process.env[name];
      await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
      for (const name of mediaEnv) expect(spawnAgent.envs[0]![name]).toBe('0');

      process.env.GROK_IMAGE_GEN = '1';
      await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
      expect(spawnAgent.envs[1]!.GROK_IMAGE_GEN).toBe('1');
      expect(spawnAgent.envs[1]!.GROK_VIDEO_GEN).toBe('0');

      delete process.env.GROK_IMAGE_GEN;
      await launchGrokAgent({ argv: ['--version'], needsServer: false, spawnServe, spawnAgent });
      for (const name of mediaEnv) expect(spawnAgent.envs[2]![name]).toBeUndefined();
    } finally {
      mediaEnv.forEach((name, i) => {
        if (saved[i] === undefined) delete process.env[name];
        else process.env[name] = saved[i];
      });
    }
  });

  it('names mlx agent as the resume command, keeping a user override', async () => {
    const saved = process.env.GROK_RESUME_COMMAND;
    try {
      delete process.env.GROK_RESUME_COMMAND;
      await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
      expect(spawnAgent.envs[0]!.GROK_RESUME_COMMAND).toBe('mlx agent');

      process.env.GROK_RESUME_COMMAND = 'my-wrapper';
      await launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache });
      expect(spawnAgent.envs[1]!.GROK_RESUME_COMMAND).toBe('my-wrapper');
    } finally {
      if (saved === undefined) delete process.env.GROK_RESUME_COMMAND;
      else process.env.GROK_RESUME_COMMAND = saved;
    }
  });

  // Mutation: skip the preload wait → red (grok spawned after 0 polls).
  // Mutation: keep waiting after a failed load → red (times out).
  // Mutation: drop the never-started rule → red (times out).
  it('starts grok after the preload is resident', async () => {
    let polls = 0;
    healthBody = (authorized) => {
      if (!authorized) return { status: 'ok' };
      polls += 1;
      return {
        status: 'loading',
        models: { resident: polls > 3 ? ['qwen-local'] : [] },
        work: { writerActive: polls <= 3, waitingWriters: 0 },
        lastLoad: null,
      };
    };
    const spawnedAt: number[] = [];
    const agentAfterPolls = (bin: string, argv: string[], so: SpawnOptions): ChildProcess => {
      spawnedAt.push(polls);
      return spawnAgent(bin, argv, so);
    };
    const launch = { argv: ['-c'], preloadModel: 'qwen-local', spawnServe, persistPagedCache, preloadPollMs: 5 };
    await launchGrokAgent({ ...launch, spawnAgent: agentAfterPolls });
    expect(spawnedAt).toEqual([4]);

    healthBody = (authorized) =>
      authorized
        ? { status: 'error', models: { resident: [] }, lastLoad: { label: 'qwen-local', ok: false } }
        : { status: 'ok' };
    await expect(launchGrokAgent({ ...launch, spawnAgent: agentAfterPolls })).resolves.toBe(0);
    expect(spawnedAt).toHaveLength(2);

    // Serve rejected the preload before its load bracket: nothing will load.
    healthBody = (authorized) =>
      authorized
        ? { status: 'ok', models: { resident: [] }, work: { writerActive: false, waitingWriters: 0 }, lastLoad: null }
        : { status: 'ok' };
    await expect(launchGrokAgent({ ...launch, spawnAgent: agentAfterPolls })).resolves.toBe(0);
    expect(spawnedAt).toHaveLength(3);
  });

  it('fails without starting grok when serve exits during the preload', async () => {
    healthBody = (authorized) => (authorized ? { models: { resident: [] }, lastLoad: null } : { status: 'ok' });
    spawnServe.mockImplementationOnce((_argv: string[], _so: SpawnOptions) => {
      const kill = vi.fn();
      serveKills.push(kill);
      const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), kill });
      child.stdout.end(`listening on ${serveBase}\n`);
      setTimeout(() => child.emit('exit', 1), 50);
      return child as unknown as ChildProcess;
    });
    await expect(
      launchGrokAgent({
        argv: ['-c'],
        preloadModel: 'qwen-local',
        spawnServe,
        spawnAgent,
        persistPagedCache,
        preloadPollMs: 5,
      }),
    ).rejects.toThrow('mlx serve exited (1) while loading qwen-local');
    expect(spawnAgent.envs).toHaveLength(0);
  });

  it('kills the serve child when readiness fails', async () => {
    // No banner line — the child lives but never reports a port. The
    // rejection must still reap it, or `mlx agent` leaves an orphan serve
    // consuming model memory.
    spawnServe.mockImplementationOnce((_argv: string[], _so: SpawnOptions) => {
      const kill = vi.fn();
      serveKills.push(kill);
      return Object.assign(new EventEmitter(), {
        stdout: new PassThrough(),
        kill,
      }) as unknown as ChildProcess;
    });
    await expect(
      launchGrokAgent({ argv: ['-p', 'hi'], spawnServe, spawnAgent, persistPagedCache, serveReadyTimeoutMs: 50 }),
    ).rejects.toThrow('timed out waiting for `mlx serve`');
    expect(serveKills[0]!).toHaveBeenCalledWith('SIGTERM');
  });

  it('kills the serve child when the agent fails to spawn', async () => {
    // spawn() emits 'error' without 'exit' for a non-executable binary.
    // Emitting inside the factory keeps the microtask ordered AFTER the
    // launcher attaches its own 'error' listener.
    const agentKill = vi.fn();
    const agent = Object.assign(new EventEmitter(), { kill: agentKill }) as unknown as ChildProcess;
    await expect(
      launchGrokAgent({
        argv: ['-p', 'hi'],
        spawnServe,
        persistPagedCache,
        spawnAgent: () => {
          queueMicrotask(() => agent.emit('error', new Error('spawn EACCES')));
          return agent;
        },
      }),
    ).rejects.toThrow('spawn EACCES');
    expect(serveKills[0]!).toHaveBeenCalledWith('SIGTERM');
    expect(agentKill).not.toHaveBeenCalled();
  });

  it('drains serve stdout after readiness so post-startup output does not stall the pipe', async () => {
    const serveStdout = new PassThrough();
    spawnServe.mockImplementationOnce((_argv: string[], _so: SpawnOptions) => {
      const kill = vi.fn();
      serveKills.push(kill);
      const child = Object.assign(new EventEmitter(), { stdout: serveStdout, kill });
      serveStdout.write(`listening on ${serveBase}\n`);
      return child as unknown as ChildProcess;
    });
    let agentStarted = false;
    const agent = Object.assign(new EventEmitter(), { kill: vi.fn() }) as unknown as ChildProcess;
    const launch = launchGrokAgent({
      argv: ['-p', 'hi'],
      spawnServe,
      persistPagedCache,
      spawnAgent: () => {
        agentStarted = true;
        return agent;
      },
    });
    await vi.waitFor(() => expect(agentStarted).toBe(true));
    // With `rl.close()` leaving `stdout` paused, writing beyond `highWaterMark`
    // buffers without draining (`readableLength > 0`). Resuming puts it in
    // flowing mode and drains it.
    expect(serveStdout.readableFlowing).toBe(true);
    serveStdout.write('x'.repeat(64 * 1024));
    await vi.waitFor(() => expect(serveStdout.readableLength).toBe(0));
    agent.emit('exit', 0, null);
    await expect(launch).resolves.toBe(0);
  });

  it('logs and stops the agent when serve exits unexpectedly mid-session', async () => {
    const serveChild = Object.assign(new EventEmitter(), {
      stdout: new PassThrough(),
      exitCode: null as number | null,
      signalCode: null as NodeJS.Signals | null,
      kill: vi.fn(),
    });
    serveChild.stdout.end(`listening on ${serveBase}\n`);
    spawnServe.mockImplementationOnce(() => serveChild as unknown as ChildProcess);

    const agentKill = vi.fn((signal: NodeJS.Signals) => {
      if (signal === 'SIGTERM') {
        queueMicrotask(() => agent.emit('exit', 0, null));
      }
      return true;
    });
    const agent = Object.assign(new EventEmitter(), {
      exitCode: null as number | null,
      signalCode: null as NodeJS.Signals | null,
      kill: agentKill,
    }) as unknown as ChildProcess;

    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      let agentStarted = false;
      const launch = launchGrokAgent({
        argv: ['-p', 'hi'],
        spawnServe,
        persistPagedCache,
        spawnAgent: () => {
          agentStarted = true;
          return agent;
        },
      });
      await vi.waitFor(() => expect(agentStarted).toBe(true));
      serveChild.signalCode = 'SIGKILL';
      serveChild.emit('exit', null, 'SIGKILL');
      await expect(launch).resolves.toBe(1);
      expect(agentKill).toHaveBeenCalledWith('SIGTERM');
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('signal SIGKILL'));
      expect(serveChild.kill).not.toHaveBeenCalled();
    } finally {
      errSpy.mockRestore();
    }
  });

  it('escalates to SIGKILL when the agent ignores SIGTERM after serve crashes', async () => {
    const serveChild = Object.assign(new EventEmitter(), {
      stdout: new PassThrough(),
      exitCode: null as number | null,
      signalCode: null as NodeJS.Signals | null,
      kill: vi.fn(),
    });
    serveChild.stdout.end(`listening on ${serveBase}\n`);
    spawnServe.mockImplementationOnce(() => serveChild as unknown as ChildProcess);

    const agentKill = vi.fn((signal: NodeJS.Signals) => {
      if (signal === 'SIGKILL') {
        queueMicrotask(() => agent.emit('exit', null, 'SIGKILL'));
      }
      return true;
    });
    const agent = Object.assign(new EventEmitter(), {
      exitCode: null as number | null,
      signalCode: null as NodeJS.Signals | null,
      kill: agentKill,
    }) as unknown as ChildProcess;

    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      let agentStarted = false;
      const launch = launchGrokAgent({
        argv: ['-p', 'hi'],
        spawnServe,
        persistPagedCache,
        serveStopGraceMs: 40,
        spawnAgent: () => {
          agentStarted = true;
          return agent;
        },
      });
      await vi.waitFor(() => expect(agentStarted).toBe(true));
      serveChild.exitCode = 137;
      serveChild.emit('exit', 137, null);
      await expect(launch).resolves.toBe(1);
      expect(agentKill.mock.calls).toEqual([['SIGTERM'], ['SIGKILL']]);
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('code 137'));
    } finally {
      errSpy.mockRestore();
    }
  });

  it('waits for agent kill escalation before re-raising SIGTERM when serve already crashed', async () => {
    const serveChild = Object.assign(new EventEmitter(), {
      stdout: new PassThrough(),
      exitCode: null as number | null,
      signalCode: null as NodeJS.Signals | null,
      kill: vi.fn(),
    });
    serveChild.stdout.end(`listening on ${serveBase}\n`);
    spawnServe.mockImplementationOnce(() => serveChild as unknown as ChildProcess);

    let agentExited = false;
    const agentKill = vi.fn((signal: NodeJS.Signals) => {
      if (signal === 'SIGKILL') {
        agentExited = true;
        agentMock.signalCode = 'SIGKILL';
        queueMicrotask(() => agentMock.emit('exit', null, 'SIGKILL'));
      }
      return true;
    });
    const agentMock = Object.assign(new EventEmitter(), {
      exitCode: null as number | null,
      signalCode: null as NodeJS.Signals | null,
      kill: agentKill,
    });
    const agent = agentMock as unknown as ChildProcess;

    const baseline = new Set(process.listeners('SIGTERM'));
    const reRaiseSpy = vi.spyOn(process, 'kill').mockImplementation(() => true);
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      let agentStarted = false;
      const launch = launchGrokAgent({
        argv: ['-p', 'hi'],
        spawnServe,
        persistPagedCache,
        serveStopGraceMs: 60,
        spawnAgent: () => {
          agentStarted = true;
          return agent;
        },
      });
      await vi.waitFor(() => expect(agentStarted).toBe(true));
      serveChild.signalCode = 'SIGKILL';
      serveChild.emit('exit', null, 'SIGKILL');
      expect(agentKill).toHaveBeenCalledWith('SIGTERM');

      const teardown = process.listeners('SIGTERM').find((listener) => !baseline.has(listener)) as
        | ((signal: 'SIGTERM') => void)
        | undefined;
      expect(teardown).toBeDefined();
      teardown!('SIGTERM');
      // Must NOT re-raise SIGTERM while the agent is still ignoring the crash watchdog's SIGTERM.
      await new Promise((resolvePromise) => setTimeout(resolvePromise, 15));
      expect(agentExited).toBe(false);
      expect(reRaiseSpy).not.toHaveBeenCalled();

      // After the grace expires, SIGKILL runs and only then does the launcher re-raise SIGTERM.
      await vi.waitFor(() => expect(reRaiseSpy).toHaveBeenCalledWith(process.pid, 'SIGTERM'));
      expect(agentExited).toBe(true);
      expect(agentKill.mock.calls).toEqual([['SIGTERM'], ['SIGKILL']]);
      await expect(launch).resolves.toBe(1);
    } finally {
      reRaiseSpy.mockRestore();
      errSpy.mockRestore();
    }
  });

  it('forwards SIGTERM to both children and re-raises it', async () => {
    const agentKill = vi.fn();
    const agent = Object.assign(new EventEmitter(), { kill: agentKill }) as unknown as ChildProcess;
    spawnServe.mockImplementationOnce((_argv: string[], _so: SpawnOptions) => {
      const child = Object.assign(new EventEmitter(), {
        stdout: new PassThrough(),
        exitCode: null as number | null,
        signalCode: null as NodeJS.Signals | null,
        kill: vi.fn((signal: NodeJS.Signals) => {
          setImmediate(() => {
            child.signalCode = signal;
            child.emit('exit', null, signal);
          });
          return true;
        }),
      });
      serveKills.push(child.kill);
      child.stdout.end(`listening on ${serveBase}\n`);
      return child as unknown as ChildProcess;
    });
    const baseline = new Set(process.listeners('SIGTERM'));
    const killSpy = vi.spyOn(process, 'kill').mockImplementation(() => true);
    try {
      let agentSpawned = false;
      const launch = launchGrokAgent({
        argv: ['-p', 'hi'],
        spawnServe,
        persistPagedCache,
        spawnAgent: () => {
          agentSpawned = true;
          return agent;
        },
      });
      for (let i = 0; i < 100 && !agentSpawned; i++) {
        await new Promise((resolvePromise) => setTimeout(resolvePromise, 10));
      }
      expect(agentSpawned).toBe(true);
      const teardown = process.listeners('SIGTERM').find((listener) => !baseline.has(listener)) as
        | ((signal: 'SIGTERM') => void)
        | undefined;
      expect(teardown).toBeDefined();
      teardown!('SIGTERM');
      expect(serveKills[0]!).toHaveBeenCalledWith('SIGTERM');
      expect(agentKill).toHaveBeenCalledWith('SIGTERM');
      await vi.waitFor(() => expect(killSpy).toHaveBeenCalledWith(process.pid, 'SIGTERM'));
      agent.emit('exit', 143, 'SIGTERM');
      await expect(launch).resolves.toBe(143);
    } finally {
      killSpy.mockRestore();
    }
  });

  /**
   * Run the launcher in its own process against a fake serve stuck in the
   * preload wait. `ignoreSignals` makes serve model a graceful shutdown that
   * never finishes (a preload `host.close()` awaits with no deadline).
   * `readyOnSignal` makes serve ignore the signal and report the model
   * resident only after it. `repeat` sends a second signal once the teardown
   * has started.
   */
  async function launchDuringPreload(
    signal: NodeJS.Signals,
    {
      ignoreSignals,
      graceMs,
      banner = true,
      readyTimeoutMs,
      readyOnSignal = false,
      repeat,
    }: {
      ignoreSignals: boolean;
      graceMs?: number;
      banner?: boolean;
      readyTimeoutMs?: number;
      readyOnSignal?: boolean;
      repeat?: NodeJS.Signals;
    },
  ): Promise<{
    exitSignal: NodeJS.Signals | null;
    exitMs: number;
    serveDeadAtExit: boolean;
    serveDeadAfter: boolean;
    agentStarted: boolean;
  }> {
    const dir = mkdtempSync(join(tmpdir(), 'launch-grok-signal-'));
    const pidFile = join(dir, 'serve.pid');
    const polledFile = join(dir, 'polled');
    const agentStartedFile = join(dir, 'agent-started');
    const fakeServe = join(dir, 'fake-serve.mjs');
    writeFileSync(
      fakeServe,
      `import { createServer } from 'node:http';
import { writeFileSync } from 'node:fs';
let ready = false;
${ignoreSignals ? "process.on('SIGINT', () => {});\nprocess.on('SIGTERM', () => {});" : ''}
${readyOnSignal ? "process.on('SIGINT', () => { ready = true; });\nprocess.on('SIGTERM', () => { ready = true; });" : ''}
const server = createServer((req, res) => {
  const authorized = req.headers.authorization !== undefined;
  if (authorized) writeFileSync(${JSON.stringify(polledFile)}, '');
  res.setHeader('content-type', 'application/json');
  res.end(JSON.stringify(authorized
    ? ready
      ? { status: 'ok', models: { resident: ['qwen-local'] }, work: { writerActive: false, waitingWriters: 0 }, lastLoad: { label: 'qwen-local', ok: true } }
      : { status: 'loading', models: { resident: [] }, work: { writerActive: true, waitingWriters: 0 }, lastLoad: null }
    : { status: 'ok' }));
});
server.listen(0, '127.0.0.1', () => {
  writeFileSync(${JSON.stringify(pidFile)}, String(process.pid));
  ${banner ? "console.log('listening on http://127.0.0.1:' + server.address().port);" : ''}
});
`,
    );
    const grokBuild = new URL('../../packages/cli/src/commands/agent/grok-build.ts', import.meta.url).href;
    const launcherEnv: NodeJS.ProcessEnv = {
      ...process.env,
      [MLX_AGENT_BIN_ENV]: join(root, 'mlx-agent'),
      MLX_CLI_ENTRY: fakeServe,
    };
    delete launcherEnv[MLX_AGENT_TAG_ENV];
    const launcher = spawn(
      process.execPath,
      [
        '--import',
        '@oxc-node/core/register',
        '--input-type=module',
        '-e',
        `import { spawn } from 'node:child_process';
import { writeFileSync } from 'node:fs';
const { launchGrokAgent } = await import(${JSON.stringify(grokBuild)});
// Like cli.ts: a launcher that throws exits the process.
await launchGrokAgent({
  argv: ['-c'],
  preloadModel: 'qwen-local',
  preloadPollMs: 20,
  persistPagedCache: { byDefault: true },
  ${graceMs === undefined ? '' : `serveStopGraceMs: ${graceMs},`}
  ${readyTimeoutMs === undefined ? '' : `serveReadyTimeoutMs: ${readyTimeoutMs},`}
  spawnServe: (_argv, so) => spawn(process.execPath, [${JSON.stringify(fakeServe)}], so),
  spawnAgent: () => {
    writeFileSync(${JSON.stringify(agentStartedFile)}, '');
    throw new Error('grok must not start during the preload');
  },
}).catch((err) => { console.error(err); process.exit(1); });`,
      ],
      { env: launcherEnv, stdio: ['ignore', 'ignore', 'pipe'] },
    );
    let stderr = '';
    launcher.stderr!.on('data', (chunk) => (stderr += String(chunk)));
    const alive = (pid: number): boolean => {
      try {
        process.kill(pid, 0);
        return true;
      } catch {
        return false;
      }
    };
    let servePid: number | undefined;
    let serveDeadAtExit = false;
    const exited = new Promise<NodeJS.Signals | null>((resolvePromise) =>
      launcher.once('exit', (_code, exitSignal) => {
        serveDeadAtExit = servePid !== undefined && !alive(servePid);
        resolvePromise(exitSignal);
      }),
    );
    try {
      const startedFile = banner ? polledFile : pidFile;
      for (let i = 0; i < 400 && !existsSync(startedFile) && launcher.exitCode === null; i++) {
        await new Promise((resolvePromise) => setTimeout(resolvePromise, 25));
      }
      expect(existsSync(startedFile), stderr).toBe(true);
      servePid = Number(readFileSync(pidFile, 'utf8'));
      expect(alive(servePid)).toBe(true);

      const signaledAt = Date.now();
      launcher.kill(signal);
      if (repeat !== undefined) {
        await new Promise((resolvePromise) => setTimeout(resolvePromise, 300));
        expect(launcher.exitCode === null && launcher.signalCode === null, stderr).toBe(true);
        launcher.kill(repeat);
      }
      const exitSignal = await exited;
      const exitMs = Date.now() - signaledAt;
      for (let i = 0; i < 200 && alive(servePid); i++) {
        await new Promise((resolvePromise) => setTimeout(resolvePromise, 25));
      }
      return {
        exitSignal,
        exitMs,
        serveDeadAtExit,
        serveDeadAfter: !alive(servePid),
        agentStarted: existsSync(agentStartedFile),
      };
    } finally {
      launcher.kill('SIGKILL');
      if (servePid !== undefined && alive(servePid)) process.kill(servePid, 'SIGKILL');
      rmSync(dir, { recursive: true, force: true });
    }
  }

  // Mutation: install the signal handlers only after the preload wait → red
  // (the serve child outlives the launcher).
  it('stops the serve child when SIGTERM lands during the preload wait', { timeout: 30_000 }, async () => {
    const result = await launchDuringPreload('SIGTERM', { ignoreSignals: false });
    expect(result.exitSignal).toBe('SIGTERM');
    expect(result.serveDeadAfter).toBe(true);
  });

  // Mutation: re-raise without waiting for serve → red (launcher exits first).
  // Mutation: drop the SIGKILL after the grace → red (serve outlives it).
  it.each(['SIGINT', 'SIGTERM'] as const)(
    'SIGKILLs a serve that ignores %s after the grace, before the launcher dies',
    { timeout: 30_000 },
    async (signal) => {
      const result = await launchDuringPreload(signal, { ignoreSignals: true, graceMs: 300 });
      expect(result.exitSignal).toBe(signal);
      expect(result.serveDeadAtExit).toBe(true);
    },
  );

  // Mutation: install the handlers with process.once → red on the same-signal
  // rows (the repeat takes the default disposition with serve alive).
  // Mutation: drop the SIGKILLs on a repeat → red (exit waits out the grace).
  it.each([
    ['SIGTERM', 'SIGTERM'],
    ['SIGTERM', 'SIGINT'],
    ['SIGINT', 'SIGINT'],
  ] as const)(
    'SIGKILLs serve at once on a repeated signal (%s then %s), then dies by the first',
    { timeout: 30_000 },
    async (first, second) => {
      const result = await launchDuringPreload(first, { ignoreSignals: true, graceMs: 8_000, repeat: second });
      expect(result.exitSignal).toBe(first);
      expect(result.serveDeadAtExit).toBe(true);
      expect(result.exitMs).toBeLessThan(4_000);
    },
  );

  // Mutation: return from the finally without awaiting the teardown → red
  // (the readiness timeout throws, the caller exits 1 with serve alive).
  it('keeps the launcher alive through the grace when startup fails mid-teardown', { timeout: 30_000 }, async () => {
    const result = await launchDuringPreload('SIGTERM', {
      ignoreSignals: true,
      graceMs: 2_500,
      banner: false,
      readyTimeoutMs: 1_000,
    });
    expect(result.exitSignal).toBe('SIGTERM');
    expect(result.serveDeadAtExit).toBe(true);
  });

  // Mutation: drop the teardown check before spawnAgent → red (grok starts
  // after the signal and is never signaled).
  it('never starts the agent when the preload settles after a signal', { timeout: 30_000 }, async () => {
    const result = await launchDuringPreload('SIGTERM', { ignoreSignals: false, readyOnSignal: true, graceMs: 1_500 });
    expect(result.exitSignal).toBe('SIGTERM');
    expect(result.serveDeadAtExit).toBe(true);
    expect(result.agentStarted).toBe(false);
  });
});
