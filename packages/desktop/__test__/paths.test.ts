/**
 * A path that is right in a dev checkout and wrong inside the .app produces a
 * blank window or a sidecar that will not fork, with nothing in any log that
 * names the path — and it is only observable after a packaging run, which is the
 * slowest feedback loop this project has.
 */

import { join, relative, sep } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { APP_RUNTIME_FILES } from '../scripts/app-layout.js';
import { LINUX_ADDON } from '../scripts/linux-payload.js';
import { bundledAddonPath, NATIVE_FILES } from '../scripts/payload.js';
import { LINUX_RUNTIME_BUILD_FILES } from '../scripts/stage-app.js';
import { resolveAppPaths, type AppLayout } from '../src/main/paths.js';

const DEV: AppLayout = {
  appPath: '/repo/packages/desktop',
  resourcesPath: '/repo/packages/desktop/node_modules/electron/dist/Electron.app/Contents/Resources',
  packaged: false,
  userData: '/Users/x/Library/Application Support/Electron',
  home: '/Users/x',
};

const PACKAGED: AppLayout = {
  appPath: '/Applications/mlx-node.app/Contents/Resources/app',
  resourcesPath: '/Applications/mlx-node.app/Contents/Resources',
  packaged: true,
  userData: '/Users/x/Library/Application Support/mlx-node',
  home: '/Users/x',
};

describe('resolveAppPaths', () => {
  it('points the launcher at the packaged CLI rather than a developer checkout', () => {
    expect(resolveAppPaths(PACKAGED).cliEntry).toBe('/Applications/mlx-node.app/Contents/Resources/app/dist/cli.js');
    expect(resolveAppPaths(DEV).cliEntry).toBe('/repo/packages/cli/dist/cli.js');
  });
  it('starts only files the staged app holds', () => {
    const paths = resolveAppPaths(PACKAGED);
    for (const entry of [
      paths.cliEntry,
      paths.sidecarEntry,
      paths.controlPanelEntry,
      paths.onePasswordEntry,
      paths.controlPanelPreload,
      paths.framePreload,
    ]) {
      expect(APP_RUNTIME_FILES).toContain(relative(PACKAGED.appPath, entry).split(sep).join('/'));
    }
  });
  it('serves the dashboard workspace build in dev', () => {
    // `vp build` in packages/dashboard/ui writes here, so a UI rebuild is live on
    // the next window load with no copy step.
    expect(resolveAppPaths(DEV).wwwRoot).toBe(join('/repo/packages/dashboard/web'));
  });

  it('serves a copied www root when packaged', () => {
    const { wwwRoot } = resolveAppPaths(PACKAGED);
    expect(wwwRoot).toBe('/Applications/mlx-node.app/Contents/Resources/www');
    // The dev layout climbs out of the desktop package; inside a bundle there is
    // no sibling workspace to climb to.
    expect(wwwRoot).not.toContain('dashboard');
  });

  it('keeps every user-writable path under userData', () => {
    for (const layout of [DEV, PACKAGED]) {
      const paths = resolveAppPaths(layout);
      expect(paths.settingsFile.startsWith(layout.userData)).toBe(true);
      expect(paths.traceDir.startsWith(layout.userData)).toBe(true);
    }
    // Never inside the bundle: a signed .app is read-only, and a write there
    // would break the code signature even if it succeeded.
    expect(resolveAppPaths(PACKAGED).settingsFile).not.toContain('.app/');
  });

  it('finds the sidecar entry beside the compiled main process', () => {
    for (const layout of [DEV, PACKAGED]) {
      expect(resolveAppPaths(layout).sidecarEntry).toBe(join(layout.appPath, 'dist/inference/index.js'));
    }
  });

  it('finds the control panel entry beside it', () => {
    for (const layout of [DEV, PACKAGED]) {
      expect(resolveAppPaths(layout).controlPanelEntry).toBe(join(layout.appPath, 'dist/control-panel/index.js'));
    }
    // Two entries, never one file doing both jobs: the whole point of CONTROL PANEL is
    // that it does not load what INFERENCE loads.
    expect(resolveAppPaths(DEV).controlPanelEntry).not.toBe(resolveAppPaths(DEV).sidecarEntry);
  });

  it('finds the 1Password helper entry beside them', () => {
    for (const layout of [DEV, PACKAGED]) {
      expect(resolveAppPaths(layout).onePasswordEntry).toBe(join(layout.appPath, 'dist/onepassword/index.js'));
    }
  });

  // `packages/core/index.cjs` checks `NAPI_RS_NATIVE_LIBRARY_PATH` first in
  // `requireNative()` and passes it straight to `require()`. Naming the
  // containing directory instead resolves back to `index.cjs` itself — a
  // circular self-require that returns half-built exports with no error at all.
  it('names the addon FILE, not the directory holding it', () => {
    for (const layout of [DEV, PACKAGED]) {
      const { nativeAddon } = resolveAppPaths(layout);
      expect(nativeAddon.endsWith(`/${NATIVE_FILES[0]}`), nativeAddon).toBe(true);
    }
  });

  // The runtime path and the packaging path are decided in two files that cannot
  // import each other — `src` must not depend on `scripts`. This is the only
  // thing keeping them together, and a mismatch is an app that packages cleanly
  // and cannot find its addon on first launch.
  it('agrees with where packaging puts the addon', () => {
    expect(resolveAppPaths(PACKAGED).nativeAddon).toBe(bundledAddonPath(PACKAGED.resourcesPath));
  });

  it('uses the Windows ARM64 addon and packaged CUDA runtime only on Windows', () => {
    const windows = resolveAppPaths({
      appPath: 'C:\\Program Files\\mlx-node\\resources\\app',
      resourcesPath: 'C:\\Program Files\\mlx-node\\resources',
      packaged: true,
      userData: 'C:\\Users\\x\\AppData\\Roaming\\mlx-node',
      home: 'C:\\Users\\x',
      platform: 'win32',
      arch: 'arm64',
    });
    expect(windows.nativeAddon).toBe(
      join('C:\\Program Files\\mlx-node\\resources', 'native', 'mlx-core.win32-arm64-msvc.node'),
    );
    expect(windows.nativeRuntimeDir).toBe(join('C:\\Program Files\\mlx-node\\resources', 'native'));
    expect(resolveAppPaths(PACKAGED).nativeRuntimeDir).toBeNull();
    expect(resolveAppPaths({ ...DEV, platform: 'win32', arch: 'arm64' }).nativeRuntimeDir).toBeNull();
  });

  it('keeps NVRTC headers in the per-user cache, outside the install folder, only for a packaged Windows app', () => {
    const windows = resolveAppPaths({
      appPath: 'C:\\Users\\x\\AppData\\Local\\Programs\\Portato\\resources\\app',
      resourcesPath: 'C:\\Users\\x\\AppData\\Local\\Programs\\Portato\\resources',
      packaged: true,
      userData: 'C:\\Users\\x\\AppData\\Roaming\\Portato',
      home: 'C:\\Users\\x',
      platform: 'win32',
      arch: 'arm64',
    });
    // An upgrade replaces the install folder; the extracted headers must outlive it.
    expect(windows.nvrtcHeadersDir).toBe(join('C:\\Users\\x', '.cache', 'mlx-node', 'nvrtc-headers'));
    expect(resolveAppPaths(PACKAGED).nvrtcHeadersDir).toBeNull();
    expect(resolveAppPaths({ ...DEV, platform: 'win32', arch: 'arm64' }).nvrtcHeadersDir).toBeNull();
    expect(resolveAppPaths({ ...PACKAGED, platform: 'linux', arch: 'arm64' }).nvrtcHeadersDir).toBeNull();
  });

  it('reads the addon out of the workspace in dev', () => {
    // The same file napi's own platform lookup would have found, so dev and the
    // bundle take the same branch of `requireNative()` rather than the packaged
    // path being exercised only by a packaged build.
    expect(resolveAppPaths(DEV).nativeAddon).toBe(join('/repo/packages/core', NATIVE_FILES[0]));
  });

  // A sandboxed preload must be CommonJS, which is why the source is `.cts` and
  // the build output is `.cjs`. Pointing `webPreferences.preload` at a `.js`
  // that does not exist fails silently: the window renders and never receives
  // its MessagePort.
  it('points at the CommonJS preload', () => {
    const { controlPanelPreload } = resolveAppPaths(DEV);
    expect(controlPanelPreload.endsWith('.cjs')).toBe(true);
    expect(controlPanelPreload).toBe(join(DEV.appPath, 'dist/preload/index.cjs'));
  });

  it('points the web sessions at the CommonJS frame preload beside it', () => {
    expect(resolveAppPaths(DEV).framePreload).toBe(join(DEV.appPath, 'dist/preload/frame.cjs'));
    expect(resolveAppPaths(PACKAGED).framePreload).toBe(join(PACKAGED.appPath, 'dist/preload/frame.cjs'));
  });

  // `nativeImage` finds `iconTemplate@2x.png` by name, and the `Template` suffix
  // is what makes macOS tint it for light/dark. Both live in the filename.
  it('points at the template icon by its template name', () => {
    expect(resolveAppPaths(DEV).trayIcon).toBe(join(DEV.appPath, 'build/iconTemplate.png'));
    expect(resolveAppPaths(DEV).windowIcon).toBeNull();
    expect(resolveAppPaths({ ...PACKAGED, platform: 'darwin' }).trayIcon).toBe(
      join(PACKAGED.appPath, 'build', 'iconTemplate.png'),
    );
    expect(resolveAppPaths({ ...PACKAGED, platform: 'darwin' }).windowIcon).toBeNull();
  });

  it('uses icon.ico for both tray and window icons on Windows', () => {
    const windows = resolveAppPaths({
      appPath: 'C:\\Program Files\\mlx-node\\resources\\app',
      resourcesPath: 'C:\\Program Files\\mlx-node\\resources',
      packaged: true,
      userData: 'C:\\Users\\x\\AppData\\Roaming\\mlx-node',
      home: 'C:\\Users\\x',
      platform: 'win32',
      arch: 'arm64',
    });
    const expected = join('C:\\Program Files\\mlx-node\\resources\\app', 'build', 'icon.ico');
    expect(windows.trayIcon).toBe(expected);
    expect(windows.windowIcon).toBe(expected);

    const windowsDev = resolveAppPaths({ ...DEV, platform: 'win32' });
    const expectedDev = join(DEV.appPath, 'build', 'icon.ico');
    expect(windowsDev.trayIcon).toBe(expectedDev);
    expect(windowsDev.windowIcon).toBe(expectedDev);
  });

  describe('Linux arm64', () => {
    const LINUX: AppLayout = {
      appPath: '/opt/Portato/resources/app',
      resourcesPath: '/opt/Portato/resources',
      packaged: true,
      userData: '/home/x/.config/mlx-node',
      home: '/home/x',
      platform: 'linux',
      arch: 'arm64',
    };

    it('loads the Linux addon from where package-linux.ts stages it', () => {
      expect(resolveAppPaths(LINUX).nativeAddon).toBe(join('/opt/Portato/resources/native', LINUX_ADDON));
      expect(resolveAppPaths({ ...DEV, platform: 'linux', arch: 'arm64' }).nativeAddon).toBe(
        join('/repo/packages/core', LINUX_ADDON),
      );
    });

    it('owns no CUDA runtime: the addon links the system CUDA', () => {
      expect(resolveAppPaths(LINUX).nativeRuntimeDir).toBeNull();
    });

    it('uses the colored tray icon and sets the window icon', () => {
      const paths = resolveAppPaths(LINUX);
      expect(paths.trayIcon).toBe(join(LINUX.appPath, 'build', 'tray.png'));
      expect(paths.windowIcon).toBe(join(LINUX.appPath, 'build', 'icon.png'));
      // Both must be files stage-app.ts copies into the Linux app.
      for (const icon of [paths.trayIcon, paths.windowIcon!]) {
        expect(LINUX_RUNTIME_BUILD_FILES).toContain(icon.slice(join(LINUX.appPath, 'build').length + 1));
      }
    });
  });
});
