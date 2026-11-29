import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { createQuitHandler } from '../src/main/quit.js';
import { createDesktopUpdater, LinuxFeedUpdater } from '../src/main/updates.js';

const require = createRequire(import.meta.url);
const { BaseUpdater } =
  require('electron-updater/out/BaseUpdater.js') as typeof import('electron-updater/out/BaseUpdater.js');
const { DebUpdater } =
  require('electron-updater/out/DebUpdater.js') as typeof import('electron-updater/out/DebUpdater.js');

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

/** The real electron-updater check (version, rollout and support rules) against a stubbed feed. */
function harness(latest: string) {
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
  const client = new LinuxFeedUpdater(app);
  client.logger = null;
  const feed = vi
    .spyOn(client as unknown as { getUpdateInfoAndProvider(): Promise<unknown> }, 'getUpdateInfoAndProvider')
    .mockResolvedValue({
      info: {
        version: latest,
        files: [{ url: `Portato-${latest}-linux-arm64.deb`, sha512: 'c2hh', size: 1 }],
        path: `Portato-${latest}-linux-arm64.deb`,
        sha512: 'c2hh',
        releaseDate: '2026-11-29T00:00:00.000Z',
      },
      provider: {},
    });
  const downloadUpdate = vi.spyOn(client, 'downloadUpdate');
  const quitAndInstall = vi.spyOn(client, 'quitAndInstall');
  const requestQuit = vi.fn();
  const report = vi.fn();
  const updater = createDesktopUpdater({
    enabled: true,
    systemVersion: '6.11.0-1016-nvidia',
    native: client,
    squirrel: { on: () => {} },
    notifyOnly: true,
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
  return { app, client, feed, downloadUpdate, quitAndInstall, updater, quit, requestQuit, report };
}

describe('LinuxFeedUpdater', () => {
  it('is not an installing updater', () => {
    const { client } = harness('0.0.14');
    expect(client).not.toBeInstanceOf(DebUpdater);
    expect(client).not.toBeInstanceOf(BaseUpdater);
    expect(client.autoDownload).toBe(false);
    expect(client.autoInstallOnAppQuit).toBe(false);
    expect(() => client.quitAndInstall()).toThrow('installed with apt');
  });

  it('finds a newer release in the feed without downloading it', async () => {
    const { updater, feed, downloadUpdate, report } = harness('0.0.14');
    updater.start();
    await vi.advanceTimersByTimeAsync(0);
    expect(feed).toHaveBeenCalledTimes(1);
    expect(updater.status()).toBe('available');
    expect(updater.availableVersion()).toBe('0.0.14');
    expect(downloadUpdate).not.toHaveBeenCalled();
    expect(report).not.toHaveBeenCalled();
  });

  it('reports up to date when the feed has this version', async () => {
    const { updater, downloadUpdate } = harness('0.0.13');
    updater.start();
    await vi.advanceTimersByTimeAsync(0);
    expect(updater.status()).toBe('current');
    expect(downloadUpdate).not.toHaveBeenCalled();
  });

  it('never installs, on Restart to Update or on quit', async () => {
    const { app, updater, downloadUpdate, quitAndInstall, quit, requestQuit } = harness('0.0.14');
    updater.start();
    await vi.advanceTimersByTimeAsync(0);
    updater.restartAndInstall();
    expect(requestQuit).not.toHaveBeenCalled();
    quit({ preventDefault: vi.fn() });
    await vi.advanceTimersByTimeAsync(0);
    expect(app.quit).toHaveBeenCalledTimes(1);
    expect(quitAndInstall).not.toHaveBeenCalled();
    expect(downloadUpdate).not.toHaveBeenCalled();
    expect(app.onQuit).not.toHaveBeenCalled();
  });
});

describe('desktop main process', () => {
  it('never constructs DebUpdater', () => {
    const source = readFileSync(join(import.meta.dirname, '..', 'src', 'main', 'index.ts'), 'utf8');
    expect(source).not.toContain('DebUpdater');
    expect(source).toContain('new LinuxFeedUpdater()');
  });
});
