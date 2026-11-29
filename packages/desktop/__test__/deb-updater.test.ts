import { EventEmitter } from 'node:events';
import { createRequire, Module } from 'node:module';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { createQuitHandler } from '../src/main/quit.js';
import { createDesktopUpdater } from '../src/main/updates.js';

const require = createRequire(import.meta.url);
const { DebUpdater } =
  require('electron-updater/out/DebUpdater.js') as typeof import('electron-updater/out/DebUpdater.js');

const DEB = '/home/u/.cache/ai.mlxnode.desktop-updater/pending/Portato-0.0.14-linux-arm64.deb';

type SpawnSyncLog = (cmd: string, args?: string[]) => string;

/**
 * BaseUpdater's quit after a successful install runs `require('electron').autoUpdater.emit(...)` from a
 * `setImmediate`. Electron is the one native boundary replaced; DebUpdater's install, sudo and relaunch logic is the
 * shipped library code.
 */
let restoreElectron: () => void = () => {};
beforeEach(() => {
  vi.useFakeTimers();
  const electronPath = require.resolve('electron');
  const previous = require.cache[electronPath];
  const electronModule = new Module(electronPath);
  electronModule.exports = { autoUpdater: new EventEmitter() };
  require.cache[electronPath] = electronModule;
  restoreElectron = () => {
    if (previous) require.cache[electronPath] = previous;
    else delete require.cache[electronPath];
  };
});
afterEach(() => {
  restoreElectron();
  vi.useRealTimers();
});

function harness(options: { failInstall?: boolean } = {}) {
  const app = {
    version: '0.0.13',
    name: 'Portato',
    isPackaged: true,
    appUpdateConfigPath: '',
    userDataPath: '',
    baseCachePath: '',
    whenReady: async () => {},
    relaunch: vi.fn(),
    quit: vi.fn(),
    onQuit: vi.fn(),
  };
  const client = new DebUpdater(undefined, app);
  client.logger = null;
  vi.spyOn(client, 'checkForUpdates').mockResolvedValue(null);

  // A CI runner may run tests as root, where DebUpdater skips pkexec.
  vi.spyOn(client as unknown as { isRunningAsRoot(): boolean }, 'isRunningAsRoot').mockReturnValue(false);
  const installs: string[][] = [];
  const available = new Set(['dpkg', 'apt', 'pkexec']);
  const spawn = vi
    .spyOn(client as unknown as { spawnSyncLog: SpawnSyncLog }, 'spawnSyncLog')
    .mockImplementation((cmd, args = []) => {
      if (cmd === 'command') {
        if (available.has(args[1] ?? '')) return `/usr/bin/${args[1]}`;
        throw new Error(`Command command exited with code 1`);
      }
      installs.push([cmd, ...args]);
      if (options.failInstall === true) throw new Error(`Command ${cmd} exited with code 126`);
      return '';
    });
  // What a finished download leaves behind (DownloadedUpdateHelper after executeDownload).
  Object.assign(client, {
    downloadedUpdateHelper: { file: DEB, downloadedFileInfo: { isAdminRightsRequired: false } },
  });

  const requestQuit = vi.fn();
  const report = vi.fn();
  const updater = createDesktopUpdater({
    enabled: true,
    systemVersion: '6.11.0-1016-nvidia',
    native: client,
    squirrel: client,
    installOnPlainQuit: false,
    isSystemSupported: () => true,
    onChange: vi.fn(),
    requestQuit,
    report,
  });
  const quit = createQuitHandler({
    beginShutdown: () => updater.stop(),
    shutdown: () => Promise.resolve(),
    deadlineMs: 14_000,
    installUpdate: (completeQuit) => updater.installOnQuit(completeQuit),
    shouldRelaunch: () => false,
    relaunch: app.relaunch,
    quit: app.quit,
    report,
  });
  requestQuit.mockImplementation(() => quit({ preventDefault: vi.fn() }));
  updater.start();
  client.emit('update-downloaded', {
    version: '0.0.14',
    files: [],
    path: 'Portato-0.0.14-linux-arm64.deb',
    sha512: '',
    releaseDate: '2026-11-29T00:00:00Z',
    downloadedFile: DEB,
  });
  return { app, client, updater, quit, report, installs, spawn };
}

describe('DebUpdater', () => {
  it('is configured not to install on quit by itself', () => {
    const { client, updater } = harness();
    expect(client.autoInstallOnAppQuit).toBe(false);
    expect(updater.status()).toBe('ready');
  });

  it('leaves the downloaded package alone on an ordinary quit', async () => {
    const { app, quit, installs, report } = harness();
    quit({ preventDefault: vi.fn() });
    await vi.advanceTimersByTimeAsync(0);
    expect(installs).toEqual([]);
    expect(app.quit).toHaveBeenCalledTimes(1);
    expect(app.relaunch).not.toHaveBeenCalled();
    expect(app.onQuit).not.toHaveBeenCalled();
    expect(report).not.toHaveBeenCalled();
  });

  it('installs through pkexec dpkg -i after Restart to Update, then relaunches and quits', async () => {
    const { app, updater, installs, report } = harness();
    updater.restartAndInstall();
    await vi.advanceTimersByTimeAsync(0);
    expect(installs).toEqual([['pkexec', '--disable-internal-agent', '/bin/bash', '-c', `'dpkg -i ${DEB}'`]]);
    expect(app.relaunch).toHaveBeenCalledTimes(1);
    expect(app.quit).toHaveBeenCalledTimes(1);
    expect(report).not.toHaveBeenCalled();
  });

  it('reports a dismissed password prompt and finishes quitting without relaunching', async () => {
    const { app, updater, installs, report } = harness({ failInstall: true });
    updater.restartAndInstall();
    await vi.advanceTimersByTimeAsync(0);
    // DebUpdater retries a failed `dpkg -i` with `apt-get install -f`, a second prompt.
    expect(installs.map((command) => command.at(-1))).toEqual([`'dpkg -i ${DEB}'`, `'apt-get install -f -y'`]);
    expect(report).toHaveBeenCalledTimes(1);
    expect(app.relaunch).not.toHaveBeenCalled();
    expect(app.quit).toHaveBeenCalledTimes(1);
  });
});
