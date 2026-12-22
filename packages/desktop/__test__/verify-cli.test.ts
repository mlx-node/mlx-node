import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test';

import { APP_ENTRIES, APP_KEPT_PACKAGES } from '../scripts/app-layout.js';
import { genuiAddonFile, stageApp } from '../scripts/stage-app.js';
import {
  buildPackagedCoreAddonProbeScript,
  buildPackagedRuntimeProbeScript,
  bundledCliConfig,
  bundledCliProbeEnv,
  driverLibraryEnv,
  hasAgentVersionBanner,
  packagedCoreAddonProbeEnv,
  packagedNativeRuntimeEnv,
  packagedRuntimeProbeEnv,
  verifyBundledCli,
  verifyPackagedAgent,
  verifyPackagedCoreAddon,
  verifyPackagedNativeRuntime,
} from '../scripts/verify-cli.js';

describe.skipIf(process.platform === 'win32')('verifyPackagedAgent', () => {
  let dir: string;
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-verify-agent-'));
  });
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  const agentPrinting = (name: string, line: string): string => {
    const path = join(dir, name);
    writeFileSync(path, `#!/bin/sh\necho "${line}"\n`);
    chmodSync(path, 0o755);
    return path;
  };

  it('returns the version the binary prints, and refuses anything else', () => {
    const good = agentPrinting('good', 'grok 1.0.45 (23bc6bfc)');
    expect(verifyPackagedAgent(good, dir, process.platform)).toBe('grok 1.0.45 (23bc6bfc)');
    const bad = agentPrinting('bad', 'not an agent');
    expect(() => verifyPackagedAgent(bad, dir, process.platform)).toThrow(/did not report its version: not an agent/);
  });
});

describe('hasAgentVersionBanner', () => {
  it.each(['1.0.45', '0.0.17', '1.2.3-rc.1', '1.2.3.4', '  1.0.45  ', '1.0.45 (d49757ec37ce)'])(
    'accepts the legacy bare version in %j',
    (banner) => {
      expect(hasAgentVersionBanner(banner)).toBe(true);
    },
  );

  it.each(['grok 1.0.45 (d49757ec37ce)', 'grok 1.0.45', 'grok 0.0.17 (hash)'])(
    'accepts the grok-branded banner in %j',
    (banner) => {
      expect(hasAgentVersionBanner(banner)).toBe(true);
    },
  );

  it.each([
    '',
    '   ',
    'grok',
    'grok ',
    'grok\n1.0.45',
    'grok 1.0',
    'grok 1.0.x',
    'mlx-agent 1.0.45',
    'v1.0.45',
    '1.0',
    '1.0.x',
    'x1.0.45',
  ])('rejects malformed output in %j', (banner) => {
    expect(hasAgentVersionBanner(banner)).toBe(false);
  });
});

describe('packagedRuntimeProbeEnv', () => {
  it('builds an isolated POSIX environment without native library overrides', () => {
    const env = packagedRuntimeProbeEnv('/tmp/probe-home', 'darwin', {
      PATH: '/opt/homebrew/bin:/usr/bin',
      NAPI_RS_NATIVE_LIBRARY_PATH: '/stale/mlx-core.darwin-arm64.node',
      MLX_CORE_NATIVE_LIBRARY_PATH: '/stale/core.node',
      UNRELATED_SECRET: 'should-not-leak',
    });

    expect(env).toEqual({
      ELECTRON_RUN_AS_NODE: '1',
      HOME: '/tmp/probe-home',
      PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
    });
    expect(env).not.toHaveProperty('NAPI_RS_NATIVE_LIBRARY_PATH');
    expect(env).not.toHaveProperty('MLX_CORE_NATIVE_LIBRARY_PATH');
  });

  it('builds an isolated Windows environment preserving SystemRoot/WINDIR and omitting native overrides', () => {
    const env = packagedRuntimeProbeEnv('C:\\Users\\ci\\probe-home', 'win32', {
      systemroot: 'D:\\Windows',
      windir: 'D:\\Windows',
      NAPI_RS_NATIVE_LIBRARY_PATH: 'C:\\stale\\mlx-core.win32-arm64-msvc.node',
      MLX_CORE_NATIVE_LIBRARY_PATH: 'C:\\stale\\core.node',
      Path: 'C:\\Program Files\\nodejs',
    });

    expect(env.ELECTRON_RUN_AS_NODE).toBe('1');
    expect(env.HOME).toBe('C:\\Users\\ci\\probe-home');
    expect(env.USERPROFILE).toBe('C:\\Users\\ci\\probe-home');
    expect(env.TEMP).toBe('C:\\Users\\ci\\probe-home');
    expect(env.TMP).toBe('C:\\Users\\ci\\probe-home');
    expect(env.SystemRoot).toBe('D:\\Windows');
    expect(env.WINDIR).toBe('D:\\Windows');
    expect(env.PATH).toBe('D:\\Windows\\System32;D:\\Windows');
    expect(env).not.toHaveProperty('NAPI_RS_NATIVE_LIBRARY_PATH');
    expect(env).not.toHaveProperty('MLX_CORE_NATIVE_LIBRARY_PATH');
  });

  it('falls back to C:\\Windows on win32 when SystemRoot and WINDIR are unset', () => {
    const env = packagedRuntimeProbeEnv('C:\\Temp\\home', 'win32', {});
    expect(env.SystemRoot).toBe('C:\\Windows');
    expect(env.WINDIR).toBe('C:\\Windows');
    expect(env.PATH).toBe('C:\\Windows\\System32;C:\\Windows');
  });
});

describe('buildPackagedRuntimeProbeScript', () => {
  it('safely escapes Windows backslash paths via JSON.stringify and enforces appDir confinement', () => {
    const winAppDir = 'C:\\Users\\runner\\mlx-node\\resources\\app';
    const script = buildPackagedRuntimeProbeScript(winAppDir);
    expect(script).toContain(`const appDir = realpathSync(resolve(${JSON.stringify(winAppDir)}));`);
    expect(script).toContain('resolved outside packaged appDir');
  });
});

describe('verifyPackagedNativeRuntime', () => {
  const repoRoot = resolve(import.meta.dirname, '..', '..', '..');
  // The probe loads genui, so this host needs the addon `yarn build:native` makes for it (arm64 only).
  const hasRuntimeDeps =
    Object.values(APP_ENTRIES).every((entry) =>
      existsSync(join(repoRoot, 'packages', entry.package.slice('@mlx-node/'.length), entry.file)),
    ) &&
    Object.keys(APP_KEPT_PACKAGES).every((name) => existsSync(join(repoRoot, 'node_modules', name, 'package.json'))) &&
    process.arch === 'arm64' &&
    existsSync(join(repoRoot, 'packages', 'genui', genuiAddonFile(process.platform)));
  const stage = mkdtempSync(join(tmpdir(), 'mlx-runtime-probe-app-'));
  const appDir = join(stage, 'app');
  beforeAll(async () => {
    if (hasRuntimeDeps) await stageApp({ repoRoot, stageDir: appDir, platform: process.platform });
  });
  afterAll(() => rmSync(stage, { recursive: true, force: true }));

  it.skipIf(!hasRuntimeDeps)(
    'exercises Keyring, genui, Canvas, pdfjs-dist assets, and Clairic PDF rasterization of a staged app in a live subprocess',
    () => {
      const home = mkdtempSync(join(tmpdir(), 'mlx-runtime-probe-test-'));
      try {
        expect(() =>
          verifyPackagedNativeRuntime({
            executable: process.execPath,
            appDir,
            home,
          }),
        ).not.toThrow();

        // A subdirectory inside the checkout that has no packaged node_modules
        // must fail instead of silently resolving deps from the ancestor checkout.
        expect(() =>
          verifyPackagedNativeRuntime({
            executable: process.execPath,
            appDir: join(repoRoot, 'packages', 'desktop'),
            home,
          }),
        ).toThrow(/resolved outside packaged appDir/);
      } finally {
        rmSync(home, { recursive: true, force: true });
      }
    },
  );
});

describe('bundledCliConfig', () => {
  it('points the launcher at the Linux package layout', () => {
    expect(
      bundledCliConfig(
        {
          executable: '/opt/Portato/portato',
          resourcesDir: '/opt/Portato/resources',
          addonFile: 'mlx-core.linux-arm64-gnu.node',
          platform: 'linux',
        },
        '/tmp/home',
      ),
    ).toEqual({
      executable: '/opt/Portato/portato',
      entry: '/opt/Portato/resources/app/dist/cli.js',
      nativeAddon: '/opt/Portato/resources/native/mlx-core.linux-arm64-gnu.node',
      modelsDir: '/tmp/home/models',
    });
  });

  it('keeps the macOS bundle layout', () => {
    const resources = '/Applications/Portato.app/Contents/Resources';
    expect(
      bundledCliConfig(
        {
          executable: '/Applications/Portato.app/Contents/MacOS/Portato',
          resourcesDir: resources,
          addonFile: 'mlx-core.darwin-arm64.node',
          platform: 'darwin',
        },
        '/tmp/home',
      ).nativeAddon,
    ).toBe(join(resources, 'native', 'mlx-core.darwin-arm64.node'));
  });
});

describe('packagedCoreAddonProbeEnv', () => {
  it('names the packaged addon through the core-only override and never the generic one', () => {
    const env = packagedCoreAddonProbeEnv(
      '/tmp/home',
      '/opt/Portato/resources/native/mlx-core.linux-arm64-gnu.node',
      undefined,
      {
        NAPI_RS_NATIVE_LIBRARY_PATH: '/stale/mlx-core.linux-arm64-gnu.node',
        LD_LIBRARY_PATH: '/home/runner/cuda/lib64',
      },
    );
    expect(env).toEqual({
      ELECTRON_RUN_AS_NODE: '1',
      HOME: '/tmp/home',
      PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
      MLX_CORE_NATIVE_LIBRARY_PATH: '/opt/Portato/resources/native/mlx-core.linux-arm64-gnu.node',
    });
  });

  it('adds only the named driver library directory to the loader path', () => {
    const env = packagedCoreAddonProbeEnv('/tmp/home', '/addon.node', '/usr/local/cuda-13.0/compat', {});
    expect(env.LD_LIBRARY_PATH).toBe('/usr/local/cuda-13.0/compat');
    expect(env).not.toHaveProperty('NAPI_RS_NATIVE_LIBRARY_PATH');
  });
});

describe('verifyPackagedCoreAddon', () => {
  function fakeApp(backend: string): { root: string; appDir: string; addon: string } {
    const root = mkdtempSync(join(tmpdir(), 'mlx-core-probe-test-'));
    const appDir = join(root, 'resources', 'app');
    const core = join(appDir, 'node_modules', '@mlx-node', 'core');
    mkdirSync(core, { recursive: true });
    writeFileSync(join(appDir, 'package.json'), '{"name":"app","type":"module"}');
    writeFileSync(join(core, 'package.json'), '{"name":"@mlx-node/core","main":"index.cjs"}');
    // Stands in for the staged loader: the override is the only way to the binding.
    writeFileSync(join(core, 'index.cjs'), 'module.exports = require(process.env.MLX_CORE_NATIVE_LIBRARY_PATH);\n');
    const addon = join(root, 'resources', 'native', 'fake-addon.cjs');
    mkdirSync(join(root, 'resources', 'native'), { recursive: true });
    writeFileSync(addon, `exports.getRuntimeCapabilities = () => ({ backend: ${JSON.stringify(backend)} });\n`);
    return { root, appDir, addon };
  }

  it.each(['cpu', 'cuda'])('accepts the %s backend from the packaged binding', (backend) => {
    const { root, appDir, addon } = fakeApp(backend);
    try {
      expect(verifyPackagedCoreAddon({ executable: process.execPath, appDir, addon, home: root })).toBe(backend);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects any other backend', () => {
    const { root, appDir, addon } = fakeApp('metal');
    try {
      expect(() => verifyPackagedCoreAddon({ executable: process.execPath, appDir, addon, home: root })).toThrow(
        /unexpected backend: metal/,
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('reports the loader error when the binding cannot load', () => {
    const { root, appDir } = fakeApp('cpu');
    try {
      expect(() =>
        verifyPackagedCoreAddon({
          executable: process.execPath,
          appDir,
          addon: join(root, 'missing.node'),
          home: root,
        }),
      ).toThrow(/Packaged core addon probe failed[\s\S]*missing\.node/);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('refuses a core package resolved from an ancestor of the packaged app', () => {
    const { root, appDir, addon } = fakeApp('cpu');
    try {
      const nested = join(appDir, 'nested');
      mkdirSync(nested);
      writeFileSync(join(nested, 'package.json'), '{"name":"nested"}');
      expect(() =>
        verifyPackagedCoreAddon({ executable: process.execPath, appDir: nested, addon, home: root }),
      ).toThrow(/resolved outside packaged appDir/);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('confines resolution to the packaged appDir', () => {
    const script = buildPackagedCoreAddonProbeScript('/opt/Portato/resources/app');
    expect(script).toContain('const appDir = realpathSync(resolve("/opt/Portato/resources/app"));');
    expect(script).toContain('resolved outside packaged appDir');
  });
});

describe('driver library directory on GPU-less Linux runners', () => {
  const dir = '/tmp/cuda-driver-stub';

  it('reaches the loader only on Linux and only when a directory is given', () => {
    expect(driverLibraryEnv('linux', dir)).toEqual({ LD_LIBRARY_PATH: dir });
    expect(driverLibraryEnv('linux', undefined)).toEqual({});
    expect(driverLibraryEnv('darwin', dir)).toEqual({});
    expect(driverLibraryEnv('win32', dir)).toEqual({});
  });

  it('is part of the CLI and native-runtime probe environments on Linux', () => {
    expect(bundledCliProbeEnv('/tmp/home', 'linux', dir)).toEqual({
      PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
      HOME: '/tmp/home',
      LD_LIBRARY_PATH: dir,
    });
    expect(bundledCliProbeEnv('/tmp/home', 'linux')).toEqual({
      PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
      HOME: '/tmp/home',
    });
    expect(bundledCliProbeEnv('/tmp/home', 'darwin', dir)).not.toHaveProperty('LD_LIBRARY_PATH');
    expect(
      packagedNativeRuntimeEnv({
        executable: '/x',
        appDir: '/a',
        home: '/tmp/home',
        platform: 'linux',
        driverLibraryDir: dir,
      }),
    ).toEqual({
      ELECTRON_RUN_AS_NODE: '1',
      HOME: '/tmp/home',
      PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
      LD_LIBRARY_PATH: dir,
    });
    expect(
      packagedNativeRuntimeEnv({
        executable: '/x',
        appDir: '/a',
        home: '/tmp/home',
        platform: 'darwin',
        driverLibraryDir: dir,
      }),
    ).not.toHaveProperty('LD_LIBRARY_PATH');
  });

  /**
   * Runs the real launcher and `verifyBundledCli` against a stand-in executable that logs the `LD_LIBRARY_PATH` each
   * subprocess saw: every one that can load the addon must get the directory. The launcher's own `delegate --help`
   * check inherits the host environment, as in the app.
   */
  function runVerifyBundledCli(platform: NodeJS.Platform, driverLibraryDir: string | undefined): Promise<string[]> {
    const root = mkdtempSync(join(tmpdir(), 'mlx-verify-cli-env-'));
    const resources = join(root, 'resources');
    const log = join(root, 'calls.log');
    const executable = join(root, 'portato');
    mkdirSync(join(resources, 'app', 'dist'), { recursive: true });
    mkdirSync(join(resources, 'native'), { recursive: true });
    writeFileSync(join(resources, 'app', 'dist', 'cli.js'), '');
    writeFileSync(join(resources, 'native', 'addon.node'), '');
    writeFileSync(
      executable,
      [
        '#!/bin/sh',
        `if [ "$1" = "--input-type=module" ]; then cmd=native-runtime; else shift; cmd="$*"; fi`,
        `printf '%s|%s\\n' "$cmd" "\${LD_LIBRARY_PATH:-}" >> ${JSON.stringify(log)}`,
        'case "$cmd" in',
        "  'delegate --help') echo 'Usage: mlx delegate'; echo 'mlx delegate github' ;;",
        "  'agent --version') echo '1.2.3' ;;",
        "  native-runtime) echo 'ok:4x4' ;;",
        "  *) echo 'Usage: mlx'" + ' ;;',
        'esac',
        '',
      ].join('\n'),
    );
    chmodSync(executable, 0o755);
    return verifyBundledCli({
      executable,
      resourcesDir: resources,
      addonFile: 'addon.node',
      platform,
      driverLibraryDir,
    })
      .then(() => readFileSync(log, 'utf8').trim().split('\n'))
      .finally(() => rmSync(root, { recursive: true, force: true }));
  }

  it.skipIf(process.platform === 'win32')(
    'reaches agent --version, every download --help, and the native runtime probe on Linux',
    async () => {
      const calls = await runVerifyBundledCli('linux', dir);
      expect(calls).toEqual([
        `delegate --help|${process.env.LD_LIBRARY_PATH ?? ''}`,
        `agent --version|${dir}`,
        `download --help|${dir}`,
        `download model --help|${dir}`,
        `download dataset --help|${dir}`,
        `native-runtime|${dir}`,
      ]);
    },
  );

  it.skipIf(process.platform === 'win32')('is absent without a directory and on macOS', async () => {
    for (const [platform, driverLibraryDir] of [
      ['linux', undefined],
      ['darwin', dir],
    ] as const) {
      const calls = await runVerifyBundledCli(platform, driverLibraryDir);
      expect(calls.slice(1).every((call) => call.endsWith('|'))).toBe(true);
      expect(calls).toHaveLength(6);
    }
  });
});
