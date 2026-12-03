import electronUpdater from 'electron-updater';
import type { AppUpdater } from 'electron-updater';
import type { AppAdapter } from 'electron-updater/out/AppAdapter.js';

import { APP_NAME } from '../app-name.js';
import type { CompleteQuit } from './quit.js';

export const UPDATE_INTERVAL_MS = 6 * 60 * 60 * 1_000;
const STABLE_VERSION = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/;

export type UpdateStatus =
  | 'disabled'
  | 'idle'
  | 'checking'
  | 'downloading'
  | 'current'
  | 'available'
  | 'ready'
  | 'installing'
  | 'error';

export interface UpdatePresentation {
  label: string;
  enabled: boolean;
}

export function presentUpdate(
  status: UpdateStatus,
  percent: number | null = null,
  available: string | null = null,
): UpdatePresentation {
  switch (status) {
    case 'disabled':
      return { label: 'Updates Unavailable in This Build', enabled: false };
    case 'idle':
      return { label: 'Check for Updates…', enabled: true };
    case 'checking':
      return { label: 'Checking for Updates…', enabled: false };
    case 'downloading':
      return { label: percent === null ? 'Downloading Update…' : `Downloading Update… ${percent}%`, enabled: false };
    case 'current':
      return { label: 'Up to Date — Check Again…', enabled: true };
    case 'available':
      return { label: available === null ? 'Download Update…' : `Download ${APP_NAME} ${available}…`, enabled: true };
    case 'ready':
      return { label: 'Restart to Update…', enabled: true };
    case 'installing':
      return { label: 'Restarting to Update…', enabled: false };
    case 'error':
      return { label: 'Update Failed — Try Again…', enabled: true };
  }
}

/** True when running inside a packaged Microsoft Store (MSIX) container on Windows. */
export function isWindowsStoreRuntime(proc: { platform?: string; windowsStore?: boolean } = process): boolean {
  return proc.platform === 'win32' && proc.windowsStore === true;
}

/**
 * Only packaged stable release builds participate in the public release feed: signed macOS arm64, and the Linux arm64
 * `.deb` (DGX Spark).
 */
export function canAutoUpdate(options: {
  packaged: boolean;
  enabled: boolean;
  platform: string;
  arch: string;
  version: string;
  windowsStore?: boolean;
}): boolean {
  return (
    options.packaged &&
    options.enabled &&
    options.windowsStore !== true &&
    (options.platform === 'darwin' || options.platform === 'linux') &&
    options.arch === 'arm64' &&
    STABLE_VERSION.test(options.version)
  );
}

/** The library defaults to Darwin kernel versions; our manifest uses macOS versions. */
export function isMacUpdateSupported(systemVersion: string, minimumSystemVersion: string | undefined): boolean {
  const valid = /^\d+(?:\.\d+){0,2}$/;
  if (minimumSystemVersion === undefined || !valid.test(minimumSystemVersion) || !valid.test(systemVersion))
    return false;
  const current = systemVersion.split('.').map(Number);
  const minimum = minimumSystemVersion.split('.').map(Number);
  for (let i = 0; i < 3; i++) {
    const difference = (current[i] ?? 0) - (minimum[i] ?? 0);
    if (difference !== 0) return difference > 0;
  }
  return true;
}

export interface DesktopUpdater {
  status(): UpdateStatus;
  progress(): number | null;
  /** The newer version a notify-only updater found, while its status is `available`. */
  availableVersion(): string | null;
  /** The newer version the last check found, on both paths: what `downloading`, `ready` and `available` are about. */
  version(): string | null;
  start(): void;
  check(): void;
  restartAndInstall(): void;
  /** Stop checks and UI notifications as soon as graceful shutdown starts. */
  stop(): void;
  /** Called only AFTER settings and child processes have finished shutting down. */
  installOnQuit(completeQuit: CompleteQuit): boolean;
}

export interface UpdateClient extends Pick<
  AppUpdater,
  | 'quitAndInstall'
  | 'autoDownload'
  | 'autoInstallOnAppQuit'
  | 'autoRunAppAfterInstall'
  | 'allowDowngrade'
  | 'allowPrerelease'
  | 'isUpdateSupported'
> {
  checkForUpdates(): Promise<{ downloadPromise?: Promise<unknown> | null } | null>;
  on(event: 'error', listener: (error: Error) => void): unknown;
  on(event: 'update-available', listener: (info?: { version?: string }) => void): unknown;
  on(event: 'update-not-available', listener: () => void): unknown;
  on(event: 'update-downloaded', listener: () => void): unknown;
  on(event: 'download-progress', listener: (progress: { percent: number }) => void): unknown;
}

/** No-op update client used where no updater applies, so `MacUpdater` is never constructed there. */
export function createNoopUpdateClient(): UpdateClient {
  return {
    autoDownload: false,
    autoInstallOnAppQuit: false,
    autoRunAppAfterInstall: false,
    allowPrerelease: false,
    allowDowngrade: false,
    isUpdateSupported: () => false,
    checkForUpdates: () => Promise.resolve(null),
    quitAndInstall: () => {},
    on: () => {},
  };
}

/** Electron is injected so download and shutdown races can be tested without a GUI. */
export function createDesktopUpdater(options: {
  enabled: boolean;
  systemVersion: string;
  native: UpdateClient;
  /** Electron's native staging event is later than MacUpdater's download event. */
  squirrel: { on(event: 'update-downloaded', listener: () => void): unknown };
  /**
   * Check the feed and report a newer version as `available`, but never download or install it (Linux, where the
   * user installs the `.deb` with apt). Default false.
   */
  notifyOnly?: boolean;
  /** Whether this system meets the feed's `minimumSystemVersion`. Default: the macOS version comparison. */
  isSystemSupported?: (minimumSystemVersion: string | undefined) => boolean;
  onChange(): void;
  requestQuit(): void;
  report(error: unknown): void;
}): DesktopUpdater {
  const notifyOnly = options.notifyOnly ?? false;
  const isSystemSupported =
    options.isSystemSupported ??
    ((minimumSystemVersion: string | undefined) => isMacUpdateSupported(options.systemVersion, minimumSystemVersion));
  let status: UpdateStatus = options.enabled ? 'idle' : 'disabled';
  let percent: number | null = null;
  let available: string | null = null;
  let found: string | null = null;
  let started = false;
  let stopped = false;
  let inFlight = false;
  let lastError: unknown;
  let installRequested = false;
  let installStarted = false;
  let installInvoked = false;
  let installFailed = false;
  let squirrelReady = false;
  let completeQuit: CompleteQuit | undefined;
  let timer: NodeJS.Timeout | null = null;

  function change(next: UpdateStatus): void {
    status = next;
    // Remember a download that finishes during the drain: a queued Finder
    // relaunch must still go through Squirrel, even after the tray is gone.
    if (!stopped) options.onChange();
  }

  function failed(error: unknown): void {
    // The library emits an error AND rejects its check/download promise.
    if (error === lastError) return;
    lastError = error;
    options.report(error);
    // If Squirrel fails after our shutdown, finish quitting. Leaving the app
    // alive here would leave an invisible process with no tray or children.
    if (installStarted) {
      if (installFailed) return;
      installFailed = true;
      completeQuit?.();
      return;
    }
    change('error');
  }

  function finishInstall(): void {
    if (!installStarted || installInvoked || installFailed || !squirrelReady) return;
    // Only release the quit handler once the native payload is ready. Allowing
    // user quits while MacUpdater waits would abort Squirrel's local transfer.
    installInvoked = true;
    completeQuit?.((relaunchRequested) => {
      // Read Finder/Dock intent at the last moment, after native staging.
      // MacUpdater uses app.quit() for false and Squirrel's relaunch for true.
      options.native.autoRunAppAfterInstall = installRequested || relaunchRequested;
      try {
        options.native.quitAndInstall();
      } catch (error) {
        failed(error);
      }
    });
  }

  if (options.enabled) {
    // Provider/cache configuration comes from Resources/app-update.yml, staged
    // before signing. Stable clients never opt into prereleases or downgrades.
    options.native.autoDownload = !notifyOnly;
    options.native.autoInstallOnAppQuit = !notifyOnly;
    options.native.allowPrerelease = false;
    options.native.allowDowngrade = false;
    options.native.isUpdateSupported = (info) =>
      STABLE_VERSION.test(info.version) && isSystemSupported(info.minimumSystemVersion);
    options.squirrel.on('update-downloaded', () => {
      squirrelReady = true;
      finishInstall();
    });
    // Keep the error listener through shutdown: an in-flight native download
    // can still fail after stop(), and an unhandled 'error' terminates MAIN.
    options.native.on('error', failed);
    options.native.on('update-available', (info) => {
      if (status !== 'checking') return;
      found = info?.version ?? null;
      if (!notifyOnly) {
        change('downloading');
        return;
      }
      available = info?.version ?? null;
      change('available');
    });
    options.native.on('update-not-available', () => {
      if (status === 'checking') change('current');
    });
    options.native.on('update-downloaded', () => {
      if (status === 'checking' || status === 'downloading') change('ready');
    });
    options.native.on('download-progress', (progress) => {
      if (status !== 'downloading' || !Number.isFinite(progress.percent)) return;
      const next = Math.max(0, Math.min(100, Math.floor(progress.percent)));
      if (next === percent) return;
      percent = next;
      if (!stopped) options.onChange();
    });
  }

  function check(): void {
    if (stopped || !options.enabled || inFlight || !['idle', 'current', 'available', 'error'].includes(status)) return;
    // Set this before calling Electron. Overlapping checks download the same
    // archive twice, including when a manual check races the interval timer.
    change('checking');
    percent = null;
    available = null;
    found = null;
    lastError = undefined;
    squirrelReady = false;
    inFlight = true;
    void (async () => {
      try {
        const result = await options.native.checkForUpdates();
        // Downloads have a separate promise. Observing only the check would
        // leave network/disk failures as unhandled rejections in MAIN.
        await result?.downloadPromise;
      } catch (error) {
        failed(error);
      } finally {
        inFlight = false;
      }
    })();
  }

  return {
    status: () => status,
    progress: () => percent,
    availableVersion: () => available,
    version: () => found,
    start(): void {
      if (started || stopped || !options.enabled) return;
      started = true;
      timer = setInterval(check, UPDATE_INTERVAL_MS);
      timer.unref();
      check();
    },
    check,
    restartAndInstall(): void {
      if (stopped || status !== 'ready') return;
      installRequested = true;
      change('installing');
      // Go through app.quit() first. quitAndInstall() closes windows BEFORE
      // before-quit, which otherwise hits our window's hide-on-close policy.
      options.requestQuit();
    },
    stop(): void {
      stopped = true;
      if (timer !== null) clearInterval(timer);
      timer = null;
    },
    installOnQuit(finishQuit): boolean {
      // Staging may fail while the children are draining. In that case finish
      // a normal quit instead of waiting for a native event that will not arrive.
      if (status !== 'ready' && !(installRequested && status === 'installing')) return false;
      if (!installStarted) {
        installStarted = true;
        completeQuit = finishQuit;
        finishInstall();
      }
      return true;
    },
  };
}

/** The GitHub release page a notify-only update points the user at. */
export function releasePageUrl(version: string): string {
  return `https://github.com/mlx-node/mlx-node/releases/tag/v${version}`;
}

/**
 * The Linux update client: electron-updater's provider, staging and version rules read `latest-linux-arm64.yml` from
 * the latest release, and nothing is ever downloaded or installed. DebUpdater would verify the `.deb` in the user's
 * cache and then hand that same user-writable path to `pkexec dpkg -i`, so another process of the same user could swap
 * the file in between and have root run its maintainer scripts.
 */
export class LinuxFeedUpdater extends electronUpdater.AppUpdater {
  constructor(app?: AppAdapter) {
    super(undefined, app);
    this.autoDownload = false;
    this.autoInstallOnAppQuit = false;
  }

  protected doDownloadUpdate(): Promise<never> {
    return Promise.reject(new Error('Linux updates are installed with apt; the app never downloads them'));
  }

  quitAndInstall(): void {
    throw new Error('Linux updates are installed with apt; the app never installs them');
  }
}
