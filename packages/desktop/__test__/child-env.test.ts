/**
 * What MAIN forces into each child's environment.
 *
 * Every one of these latches: `NAPI_RS_NATIVE_LIBRARY_PATH` is read inside
 * `requireNative()` while the sidecar's entry is still evaluating its imports,
 * and the engine's own knobs latch through a Rust `OnceLock` on first read. A
 * value that is not present at fork time can never be supplied afterwards, and
 * writing it later *succeeds silently* and changes nothing — which is why these
 * are tested as data rather than observed as behaviour.
 */

import { extname } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  buildControlPanelEnv,
  controlPanelEnvOverrides,
  onePasswordHelperEnv,
  sidecarEnvOverrides,
  TRACE_DIR_ENV,
  WINDOWS_STORE_ENV,
} from '../src/main/child-env.js';
import { resolveAppPaths } from '../src/main/paths.js';

const ADDON = '/Applications/mlx-node.app/Contents/Resources/native/mlx-core.darwin-arm64.node';

describe('sidecarEnvOverrides', () => {
  it('points NAPI_RS_NATIVE_LIBRARY_PATH at the .node FILE', () => {
    const env = sidecarEnvOverrides({ nativeAddon: ADDON, modelsDir: null });
    expect(env.NAPI_RS_NATIVE_LIBRARY_PATH).toBe(ADDON);
    // A directory here does not fail cleanly. `require(<dir with index.cjs>)`
    // resolves back to the module already being evaluated and Node hands back its
    // half-built exports: 67 keys, zero functions, no throw. See
    // `child-entries.test.ts`, which drives all three cases in a real process.
    expect(extname(env.NAPI_RS_NATIVE_LIBRARY_PATH)).toBe('.node');
  });

  it('carries the models dir only when one was chosen', () => {
    expect(sidecarEnvOverrides({ nativeAddon: ADDON, modelsDir: null })).not.toHaveProperty('MLX_MODELS_DIR');
    // Absent rather than empty: `resolveModelsDir` treats a zero-length value as
    // unset, but an empty string in a child env is indistinguishable from a bug
    // at every point in between.
    expect(sidecarEnvOverrides({ nativeAddon: ADDON, modelsDir: '/models' }).MLX_MODELS_DIR).toBe('/models');
  });

  it('points packaged Windows children at the bundled DLLs and the NVRTC headers folder', () => {
    const env = sidecarEnvOverrides({
      nativeAddon: 'C:\\app\\resources\\native\\mlx-core.win32-arm64-msvc.node',
      nativeRuntimeDir: 'C:\\app\\resources\\native',
      nvrtcHeadersDir: 'C:\\Users\\x\\.cache\\mlx-node\\nvrtc-headers',
      modelsDir: null,
      baseEnv: { Path: 'C:\\Windows\\system32' },
    });
    // The addon installs NVRTC's headers there and sets CUDA_HOME itself.
    expect(env.MLX_NVRTC_HEADERS_DIR).toBe('C:\\Users\\x\\.cache\\mlx-node\\nvrtc-headers');
    expect(env).not.toHaveProperty('CUDA_HOME');
    expect(env).not.toHaveProperty('CUDA_PATH');
    expect(env.Path).toBe('C:\\app\\resources\\native;C:\\Windows\\system32');
    expect(env).not.toHaveProperty('PATH');
    expect(env.MLX_CUDA_USE_CUDNN_SDPA).toBe('0');
  });

  it('is exactly the set that has to beat the user’s shell', () => {
    // This is the `overrides` layer of `buildChildEnv` — above the inherited
    // environment. Anything added here silently wins over a value the developer
    // exported, so the set stays small and deliberate.
    expect(Object.keys(sidecarEnvOverrides({ nativeAddon: ADDON, modelsDir: '/m' })).sort()).toEqual([
      'MLX_MODELS_DIR',
      'NAPI_RS_NATIVE_LIBRARY_PATH',
    ]);
  });
});

describe('controlPanelEnvOverrides', () => {
  it('never hands CONTROL PANEL a working addon path', () => {
    const env = controlPanelEnvOverrides({ modelsDir: '/models' });
    // CONTROL PANEL does not link the addon — that is the point of the split. Handing it
    // a working path would make an accidental `@mlx-node/lm` import load
    // silently instead of failing loudly.
    expect(env).not.toHaveProperty('NAPI_RS_NATIVE_LIBRARY_PATH');
    expect(Object.keys(env)).toEqual(['MLX_MODELS_DIR']);
  });

  it('agrees with the sidecar about where models live', () => {
    // INFERENCE serves what `resolveModelsDir` finds and the dashboard lists what
    // `defaultModelsDir` finds. Both read `MLX_MODELS_DIR`; a user who moved
    // their models in the UI would otherwise see a catalog that does not match
    // what is servable.
    const modelsDir = '/Volumes/ssd/models';
    expect(controlPanelEnvOverrides({ modelsDir }).MLX_MODELS_DIR).toBe(
      sidecarEnvOverrides({ nativeAddon: ADDON, modelsDir }).MLX_MODELS_DIR,
    );
    expect(controlPanelEnvOverrides({ modelsDir: null })).toEqual({});
  });

  it('propagates the Microsoft Store flag only when enabled', () => {
    expect(controlPanelEnvOverrides({ modelsDir: null, windowsStore: true })).toEqual({
      [WINDOWS_STORE_ENV]: '1',
    });
    expect(controlPanelEnvOverrides({ modelsDir: null, windowsStore: false })).toEqual({});
    expect(controlPanelEnvOverrides({ modelsDir: '/models' })).not.toHaveProperty(WINDOWS_STORE_ENV);
  });

  it('propagates the desktop traceDir when non-empty and omits it when absent or empty', () => {
    expect(controlPanelEnvOverrides({ modelsDir: null, traceDir: '/tmp/desktop-traces' })).toEqual({
      [TRACE_DIR_ENV]: '/tmp/desktop-traces',
    });
    expect(controlPanelEnvOverrides({ modelsDir: null, traceDir: '' })).toEqual({});
    expect(controlPanelEnvOverrides({ modelsDir: null })).not.toHaveProperty(TRACE_DIR_ENV);
  });
});

describe('buildControlPanelEnv', () => {
  it('strips inherited NAPI_RS_NATIVE_LIBRARY_PATH and MLX_CORE_NATIVE_LIBRARY_PATH case-insensitively', () => {
    const env = buildControlPanelEnv({
      baseEnv: {
        PATH: '/usr/bin',
        HOME: '/Users/dev',
        NAPI_RS_NATIVE_LIBRARY_PATH: '/stale/mlx-core.darwin-arm64.node',
        napi_rs_native_library_path: '/stale/lower.node',
        MLX_CORE_NATIVE_LIBRARY_PATH: '/stale/core.node',
        Mlx_Core_Native_Library_Path: '/stale/mixed.node',
        EMPTY_UNDEFINED: undefined,
      },
      modelsDir: '/Volumes/ssd/models',
      ledgerDir: '/Users/dev/.mlx-node/ledger',
      traceDir: '/Users/dev/Library/Logs/mlx-node',
      windowsStore: true,
      extraCaBundlePath: '/tmp/extra-ca.pem',
      desktopCli: '{"executable":"/app/mlx-node"}',
    });

    expect(env.PATH).toBe('/usr/bin');
    expect(env.HOME).toBe('/Users/dev');
    expect(env.MLX_MODELS_DIR).toBe('/Volumes/ssd/models');
    expect(env.MLX_PANEL_LEDGER_DIR).toBe('/Users/dev/.mlx-node/ledger');
    expect(env[TRACE_DIR_ENV]).toBe('/Users/dev/Library/Logs/mlx-node');
    expect(env[WINDOWS_STORE_ENV]).toBe('1');
    expect(env.NODE_EXTRA_CA_CERTS).toBe('/tmp/extra-ca.pem');
    expect(env.MLX_DESKTOP_CLI).toBe('{"executable":"/app/mlx-node"}');
    expect(env).not.toHaveProperty('EMPTY_UNDEFINED');
    for (const key of Object.keys(env)) {
      expect(key.toUpperCase()).not.toBe('NAPI_RS_NATIVE_LIBRARY_PATH');
      expect(key.toUpperCase()).not.toBe('MLX_CORE_NATIVE_LIBRARY_PATH');
    }
  });

  it('preserves inherited NODE_EXTRA_CA_CERTS when extraCaBundlePath is null and replaces it when non-null', () => {
    const preserved = buildControlPanelEnv({
      baseEnv: { NODE_EXTRA_CA_CERTS: '/etc/ssl/corp.pem' },
      modelsDir: null,
      extraCaBundlePath: null,
    });
    expect(preserved.NODE_EXTRA_CA_CERTS).toBe('/etc/ssl/corp.pem');
    expect(preserved).not.toHaveProperty('MLX_DESKTOP_CLI');

    const replaced = buildControlPanelEnv({
      baseEnv: { node_extra_ca_certs: '/etc/ssl/corp.pem' },
      modelsDir: null,
      extraCaBundlePath: '/tmp/merged-ca.pem',
    });
    expect(replaced.NODE_EXTRA_CA_CERTS).toBe('/tmp/merged-ca.pem');
    expect(replaced).not.toHaveProperty('node_extra_ca_certs');
  });
});

describe('the addon path the app will actually use', () => {
  it('is a file in both layouts', () => {
    for (const packaged of [true, false]) {
      const paths = resolveAppPaths({
        appPath: packaged ? '/Applications/mlx-node.app/Contents/Resources/app' : '/repo/packages/desktop',
        resourcesPath: '/Applications/mlx-node.app/Contents/Resources',
        packaged,
        userData: '/Users/x/Library/Application Support/mlx-node',
        home: '/Users/x',
      });
      const env = sidecarEnvOverrides({ nativeAddon: paths.nativeAddon, modelsDir: null });
      expect(extname(env.NAPI_RS_NATIVE_LIBRARY_PATH), `packaged=${packaged}`).toBe('.node');
    }
  });
});

describe('onePasswordHelperEnv', () => {
  const KEY = 'MLX_ONEPASSWORD_INTEGRATION_VERSION';

  it('builds the helper env from nothing on macOS: no NODE_OPTIONS, DYLD_* or tokens', () => {
    const env = onePasswordHelperEnv(
      {
        HOME: '/Users/me',
        USER: 'me',
        LOGNAME: 'me',
        TMPDIR: '/tmp/x',
        LANG: 'en_US.UTF-8',
        PATH: '/opt/homebrew/bin:/usr/bin',
        NODE_OPTIONS: '--require /tmp/evil.js',
        DYLD_INSERT_LIBRARIES: '/tmp/evil.dylib',
        OP_SERVICE_ACCOUNT_TOKEN: 'never',
        ELECTRON_RUN_AS_NODE: '1',
      },
      'darwin',
      '0.0.32',
      KEY,
    );
    expect(env).toEqual({
      HOME: '/Users/me',
      USER: 'me',
      LOGNAME: 'me',
      TMPDIR: '/tmp/x',
      LANG: 'en_US.UTF-8',
      PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
      [KEY]: '0.0.32',
    });
  });

  it('keeps the desktop session variables on Linux', () => {
    const env = onePasswordHelperEnv(
      {
        HOME: '/home/me',
        XDG_RUNTIME_DIR: '/run/user/1000',
        DBUS_SESSION_BUS_ADDRESS: 'unix:path=/x',
        LD_PRELOAD: 'x',
      },
      'linux',
      '0.0.32',
      KEY,
    );
    expect(env).toEqual({
      HOME: '/home/me',
      XDG_RUNTIME_DIR: '/run/user/1000',
      DBUS_SESSION_BUS_ADDRESS: 'unix:path=/x',
      PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
      [KEY]: '0.0.32',
    });
  });

  it('reads Windows names case-blind and sets a system PATH', () => {
    const env = onePasswordHelperEnv(
      { USERPROFILE: 'C:\\Users\\me', SYSTEMROOT: 'C:\\Windows', LOCALAPPDATA: 'C:\\Users\\me\\AppData\\Local' },
      'win32',
      '0.0.32',
      KEY,
    );
    expect(env).toEqual({
      USERPROFILE: 'C:\\Users\\me',
      SystemRoot: 'C:\\Windows',
      LOCALAPPDATA: 'C:\\Users\\me\\AppData\\Local',
      PATH: 'C:\\Windows\\System32;C:\\Windows',
      [KEY]: '0.0.32',
    });
  });
});
