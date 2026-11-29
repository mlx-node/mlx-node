import type { AppUpdater } from 'electron-updater';

import type { CompleteQuit } from './quit.js';

export const UPDATE_INTERVAL_MS = 6 * 60 * 60 * 1_000;
const STABLE_VERSION = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/;

export type UpdateStatus =
  | 'disabled'
  | 'idle'
  | 'checking'
  | 'downloading'
  | 'current'
  | 'ready'
  | 'installing'
  | 'error';

export interface UpdatePresentation {
  label: string;
  enabled: boolean;
}

export function presentUpdate(status: UpdateStatus, percent: number | null = null): UpdatePresentation {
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
  on(event: 'update-available', listener: () => void): unknown;
  on(event: 'update-not-available', listener: () => void): unknown;
  on(event: 'update-downloaded', listener: () => void): unknown;
  on(event: 'download-progress', listener: (progress: { percent: number }) => void): unknown;
}

/** No-op update client used where no updater applies, so `MacUpdater` or `DebUpdater` is never constructed there. */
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
  /**
   * The "payload staged" event. On macOS Electron's Squirrel event, later than MacUpdater's download event; on Linux
   * DebUpdater's own `update-downloaded`, since `dpkg -i` installs straight from the downloaded file.
   */
  squirrel: { on(event: 'update-downloaded', listener: () => void): unknown };
  /**
   * Install a downloaded update on a plain quit, not only after "Restart to Update". Default true (macOS). Linux passes
   * false: installing there asks for an administrator password, which must follow the user's click, not a quit.
   */
  installOnPlainQuit?: boolean;
  /** Whether this system meets the feed's `minimumSystemVersion`. Default: the macOS version comparison. */
  isSystemSupported?: (minimumSystemVersion: string | undefined) => boolean;
  onChange(): void;
  requestQuit(): void;
  report(error: unknown): void;
}): DesktopUpdater {
  const installOnPlainQuit = options.installOnPlainQuit ?? true;
  const isSystemSupported =
    options.isSystemSupported ??
    ((minimumSystemVersion: string | undefined) => isMacUpdateSupported(options.systemVersion, minimumSystemVersion));
  let status: UpdateStatus = options.enabled ? 'idle' : 'disabled';
  let percent: number | null = null;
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
    options.native.autoDownload = true;
    options.native.autoInstallOnAppQuit = installOnPlainQuit;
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
    options.native.on('update-available', () => {
      if (status === 'checking') change('downloading');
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
    if (stopped || !options.enabled || inFlight || !['idle', 'current', 'error'].includes(status)) return;
    // Set this before calling Electron. Overlapping checks download the same
    // archive twice, including when a manual check races the interval timer.
    change('checking');
    percent = null;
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
      if (!installOnPlainQuit && !installRequested) return false;
      if (!installStarted) {
        installStarted = true;
        completeQuit = finishQuit;
        finishInstall();
      }
      return true;
    },
  };
}
