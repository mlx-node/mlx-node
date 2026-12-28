/**
 * MAIN: app lifecycle, and the wiring between the tray, the Control Panel window, the
 * settings file and the INFERENCE supervisor.
 *
 * Nothing is decided here. Every rule that could be wrong lives in a module with
 * no Electron import — `settings.ts`, `tray-view.ts`, `window-policy.ts`,
 * `paths.ts`, `www.ts`, `supervisor/state.ts` — because `import { app } from
 * 'electron'` cannot resolve outside an Electron process and would take this
 * file's contents out of reach of every test.
 *
 * The other rule this file obeys: **MAIN never blocks.** A 3 s synchronous block
 * here was measured at 2960 ms of event-loop lag and zero IPC round-trips, with
 * the tray, the native menus and the window chrome frozen for the duration; the
 * same block inside a utilityProcess cost MAIN 3 ms. So there is no synchronous
 * filesystem work in any handler, and everything that touches disk is awaited or
 * debounced.
 */

import { lstatSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

import type { RemoteActionRequest, RemoteState } from '@mlx-node/dashboard';
import { engineEnvFor, LAUNCHER_ENGINE_POLICY } from '@mlx-node/server/host/env-policy';
import { resolveMlxNodeHome } from '@mlx-node/server/host/paths';
import {
  app,
  autoUpdater,
  BrowserWindow,
  clipboard,
  dialog,
  Menu,
  net,
  Notification,
  powerMonitor,
  powerSaveBlocker,
  safeStorage,
  screen,
  shell,
  utilityProcess,
  type MenuItemConstructorOptions,
  type WebContents,
} from 'electron';
import electronUpdater from 'electron-updater';

import { APP_ID, APP_NAME, DATA_DIR_NAME } from '../app-name.js';
import { createCliLauncher, type DesktopCliConfig } from '../cli-launcher.js';
import { CLOUDFLARE_CLIENT_FILE, cloudflareClientFromEnv, parseCloudflareClientFile } from '../cloudflare-client.js';
import { DESKTOP_QUIT_DEADLINE_MS } from '../control-panel/shutdown-timings.js';
import { GOOGLE_CLIENT_FILE, googleClientEnv, parseGoogleClientFile } from '../google-client.js';
import { INTEGRATION_VERSION_ENV } from '../onepassword/protocol.js';
import { createPanelLedger, ledgerFileName, sweepLedger, type PanelLedger } from '../panel-ledger.js';
import { deviceKindNoun } from '../remote/device-kind.js';
import { engineOffOf } from '../remote/manage.js';
import { createRemoteManager, type RemoteManager } from '../remote/manager.js';
import { createSafeStorageSecretBox } from '../remote/store.js';
import {
  collectAgentUpdateResult,
  createAgentUpdater,
  presentAgentUpdate,
  type AgentUpdateCheck,
  type AgentUpdater,
} from './agent-updates.js';
import { bindMainPort, createControlPanelBroker, type ControlPanelBroker } from './broker.js';
import { buildControlPanelEnv, onePasswordHelperEnv, sidecarEnvOverrides } from './child-env.js';
import { electronBrokerDeps } from './control-panel-child.js';
import { createDockPolicyController, type DockPolicyController } from './dock-policy.js';
import { createKeepAwake } from './keep-awake.js';
import { createLaunchVisibility } from './launch-visibility.js';
import { argsAfterRestart, createLoginItem } from './login-item.js';
import { fileMenuTemplate, viewMenuTemplate } from './menu-policy.js';
import { createNoticeBlock, noticeSettingsUrl } from './notice-block.js';
import { createNoticeRouter, type NoticeRouter, type SystemNotice } from './notices.js';
import { electronOnePasswordSpawn } from './onepassword-child.js';
import { createOnePasswordHost, type OnePasswordHost } from './onepassword-host.js';
import { createSwitchProbe, runLaunchctl } from './onepassword-switch.js';
import { resolveAppPaths, type AppPaths } from './paths.js';
import { openOnePasswordApp, pushField, pushSnapshot } from './peek-signin-electron.js';
import { createPeekSignin } from './peek-signin.js';
import { createPersonalMain, type PersonalMain } from './personal.js';
import { createPowerWatch, type PowerWatch } from './power.js';
import { installAppProtocol, registerSchemes } from './protocol.js';
import { createQuitHandler } from './quit.js';
import {
  DEFAULT_SETTINGS,
  effectiveShowInDock,
  loadSettings,
  saveSettings,
  shouldHideOnClose,
  shouldQuitAfterDisablingStatusIcon,
  type DesktopSettings,
  type Rect,
  type WindowBounds,
} from './settings.js';
import {
  classifyInstanceActivity,
  classifyLockLoss,
  classifyResolvedHandoffTarget,
  detectLegacyRunningVersion,
  formatLockLossWarning,
  formatStagedUpdateNotice,
  formatVersionHandoffPrompt,
  HANDOFF_VALIDATE_TIMEOUT_MS,
  isSameHandoffTarget,
  readLiveInstanceOwner,
  removeInstanceOwnerFile,
  resolveHandoffTargetAsync,
  shouldInspectSecondInstance,
  SINGLE_INSTANCE_PROTOCOL,
  withHandoffTimeout,
  writeInstanceOwner,
  type HandoffTarget,
  type SingleInstancePayload,
} from './single-instance.js';
import { createSmokeObserver, isSmokeRun } from './smoke.js';
import {
  createSupervisorStateWriter,
  projectSupervisorState,
  supervisorStateFilePath,
} from './supervisor-state-file.js';
import { utilityChildTransport } from './supervisor/child-utility.js';
import { createSupervisor, type Supervisor } from './supervisor/index.js';
import { prepareExtraCaBundle, securityText } from './system-ca.js';
import { claudeConnectCommand, codexConnectCommand, presentPersonal } from './tray-view.js';
import { createTray, type TrayController } from './tray.js';
import {
  createUpdateNotice,
  readAnnounced,
  updateNoticeFile,
  writeAnnounced,
  type UpdateNotice,
} from './update-notice.js';
import {
  canAutoUpdate,
  createDesktopUpdater,
  createNoopUpdateClient,
  isWindowsStoreRuntime,
  LinuxFeedUpdater,
  presentUpdate,
  releasePageUrl,
  type DesktopUpdater,
} from './updates.js';
import { createControlPanelWindowManager, type ControlPanelWindowManager } from './window.js';

/** Coalescing window for settings writes. Long enough that a drag is one write. */
const SETTINGS_SAVE_DEBOUNCE_MS = 750;

let paths: AppPaths | null = null;
let settings: DesktopSettings = DEFAULT_SETTINGS;
let saveTimer: NodeJS.Timeout | null = null;
let saveDirty = false;
/** Tail of the settings-write queue. One writer at a time — see `flushSettings`. */
let saveInFlight: Promise<void> = Promise.resolve();

let supervisor: Supervisor | null = null;
let supervisorStateWriter: ReturnType<typeof createSupervisorStateWriter> | null = null;
let tray: TrayController | null = null;
let buildTray: (() => TrayController) | null = null;
let dockPolicy: DockPolicyController | null = null;
let controlPanel: ControlPanelWindowManager | null = null;
let broker: ControlPanelBroker<WebContents> | null = null;
let remoteManager: RemoteManager | null = null;
/** The 1Password helper, started at the first Connect and kept while the app runs. */
let onePassword: OnePasswordHost | null = null;
const keepAwake = createKeepAwake({
  start: () => powerSaveBlocker.start('prevent-app-suspension'),
  stop: (id) => void powerSaveBlocker.stop(id),
});
let panelLedger: PanelLedger | null = null;
let updates: DesktopUpdater | null = null;
let updateNotice: UpdateNotice | null = null;
let notices: NoticeRouter | null = null;
let personal: PersonalMain | null = null;
let power: PowerWatch | null = null;
/** Held so a shown notification is not collected with its click handler. */
let shownNotification: Notification | null = null;
/** Same, for "{device} wants to pair"; separate so one notice never drops the other's handler. */
let shownPairNotification: Notification | null = null;
/** Same, for the one of {@link noticeBlock}. */
let shownProbe: Notification | null = null;
const noticeBlock = createNoticeBlock({
  platform: process.platform,
  changed: () => controlPanel?.noticesBlockedChanged(),
  probe: () => {
    shownProbe = new Notification({
      title: 'Notifications are on',
      body: 'Reminders and questions can show here now.',
      silent: true,
    });
    sendNotification(shownProbe);
  },
  now: () => Date.now(),
  delay,
});
let agentUpdates: AgentUpdater | null = null;
const launchVisibility = createLaunchVisibility();

/**
 * "The app is exiting", as opposed to "a window is closing". Without the
 * distinction the Control Panel window's close handler hides the window during quit and
 * the app never exits — the user is trapped in something with no Dock icon to
 * force-quit from.
 */
let quitting = false;

/** Single-flight guard covering both async target validation and the handoff dialog. */
let handoffInFlight = false;

/**
 * Number of unsettled `resolveHandoffTargetAsync` filesystem probes still running in
 * Node's threadpool (even after a `withHandoffTimeout` deadline fired). Tracked so
 * stalled network/removable-volume probes cannot accumulate and `quit.ts`'s
 * `exitBlocked` guard can still force-exit cleanly if a probe never settles.
 */
let pendingHandoffProbes = 0;

// Before the single-instance lock, whose file lives in userData. setPath throws on a missing directory.
const userDataDir = join(app.getPath('appData'), DATA_DIR_NAME);
mkdirSync(userDataDir, { recursive: true });
app.setPath('userData', userDataDir);
if (process.platform === 'win32' && !isWindowsStoreRuntime()) {
  // Match the AUMID registered by the NSIS installer so taskbar grouping and notifications use Portato.
  // Skip inside the Microsoft Store MSIX container so Windows' package AUMID stays intact.
  app.setAppUserModelId(APP_ID);
}

/**
 * MUST run before `app.whenReady()`. Chromium reads the privileged-scheme table
 * once during startup and a later registration is accepted silently and ignored,
 * so getting this order wrong produces an `app://` that resolves but has no
 * origin semantics — absolute asset paths break and the SPA renders blank.
 */
registerSchemes();

/**
 * A second launch must not start a second supervisor. Two of them fight over the
 * same models directory and the same GPU, and the first thing the user sees is
 * an inference server that mysteriously restarts.
 *
 * The loser forwards its version and executable path (via `additionalData`) so a
 * running older post-fix instance can hand off cleanly to a newer version, or
 * surfaces a clear message if a pre-fix instance holds the lock and ignores it.
 */
const currentInstancePayload: SingleInstancePayload = {
  protocol: SINGLE_INSTANCE_PROTOCOL,
  version: app.getVersion(),
  execPath: process.execPath,
  pid: process.pid,
  windowsStore: isWindowsStoreRuntime(),
  ...(isSmokeRun() ? { smoke: true } : {}),
};

let instanceOwnerFilePath: string | null = null;
let instanceOwnershipReleased = false;
function releaseSingleInstanceOwnership(): void {
  if (instanceOwnershipReleased) return;
  instanceOwnershipReleased = true;
  app.releaseSingleInstanceLock();
  if (instanceOwnerFilePath !== null) {
    removeInstanceOwnerFile(instanceOwnerFilePath);
    instanceOwnerFilePath = null;
  }
}

function startAsPrimaryInstance(): void {
  try {
    instanceOwnerFilePath = writeInstanceOwner(userDataDir, {
      protocol: SINGLE_INSTANCE_PROTOCOL,
      version: currentInstancePayload.version,
      execPath: currentInstancePayload.execPath,
      pid: currentInstancePayload.pid,
      windowsStore: currentInstancePayload.windowsStore,
      startedAt: Date.now(),
    });
  } catch (error) {
    console.warn('[mlx] could not record single-instance owner:', error);
  }
  process.on('exit', () => {
    if (instanceOwnerFilePath !== null) {
      removeInstanceOwnerFile(instanceOwnerFilePath);
      instanceOwnerFilePath = null;
    }
  });
  wire();
}

if (app.requestSingleInstanceLock(currentInstancePayload)) {
  startAsPrimaryInstance();
} else if (isSmokeRun()) {
  app.quit();
} else {
  const owner = readLiveInstanceOwner(userDataDir, process.pid);
  if (owner !== null) {
    // Live post-fix owner received our additionalData and owns activation/handoff UX.
    app.quit();
  } else if (app.requestSingleInstanceLock(currentInstancePayload)) {
    // The exiting owner released its lock between our first attempt and checking owner records.
    startAsPrimaryInstance();
  } else {
    void handleLockLoss(userDataDir);
  }
}

async function handleLockLoss(primaryUserDataDir: string): Promise<void> {
  // Redirect userData to a fresh throwaway temp directory BEFORE `whenReady()` so
  // Chromium never touches the running winner's `%APPDATA%\mlx-node` profile files.
  let tempUserData: string | null = null;
  try {
    tempUserData = mkdtempSync(join(tmpdir(), 'portato-handoff-'));
    app.setPath('userData', tempUserData);
  } catch (error) {
    if (tempUserData !== null) {
      try {
        rmSync(tempUserData, { recursive: true, force: true });
      } catch {
        // Best-effort cleanup.
      }
    }
    console.warn('[mlx] could not isolate lock-loss profile directory:', error);
    app.quit();
    return;
  }
  try {
    await app.whenReady();
    // Re-read after ready: if a concurrent post-fix winner was mid-startup when we
    // first checked, its per-owner record is now on disk and it owns the UX.
    const recheckedOwner = readLiveInstanceOwner(primaryUserDataDir, process.pid);
    const decision = classifyLockLoss(
      recheckedOwner,
      {
        version: app.getVersion(),
        execPath: process.execPath,
        pid: process.pid,
        smoke: isSmokeRun(),
      },
      {
        legacyVersion: () =>
          detectLegacyRunningVersion(resolveMlxNodeHome(), {
            version: app.getVersion(),
            pid: process.pid,
          }),
      },
    );
    if (decision.action === 'warn-older-running') {
      const warning = formatLockLossWarning({
        appName: APP_NAME,
        currentVersion: app.getVersion(),
        runningVersion: decision.runningVersion,
        platform: process.platform,
      });
      await dialog.showMessageBox({
        type: 'warning',
        title: warning.title,
        message: warning.message,
        detail: warning.detail,
        buttons: ['OK'],
      });
    }
  } catch (error) {
    console.error('[mlx] lock-loss handling failed:', error);
  } finally {
    try {
      rmSync(tempUserData, { recursive: true, force: true });
    } catch {
      // Best effort: Windows may hold temp profile handles until exit completes.
    }
    app.exit(0);
  }
}

async function showStagedUpdateNotice(incomingVersion: string): Promise<void> {
  await app.whenReady();
  if (quitting) return;
  const notice = formatStagedUpdateNotice({
    appName: APP_NAME,
    incomingVersion,
    platform: process.platform,
  });
  const options = {
    type: 'info' as const,
    title: notice.title,
    message: notice.message,
    detail: notice.detail,
    buttons: notice.buttons,
  };
  const win = controlPanel?.current() ?? null;
  if (win !== null && win.isVisible()) {
    await dialog.showMessageBox(win, options);
  } else {
    await dialog.showMessageBox(options);
  }
}

function probeHandoffTarget(execPath: string): Promise<HandoffTarget | null> {
  pendingHandoffProbes += 1;
  const probe = resolveHandoffTargetAsync(execPath, {
    platform: process.platform,
    currentWindowsStore: isWindowsStoreRuntime(),
  }).finally(() => {
    pendingHandoffProbes -= 1;
  });
  return withHandoffTimeout(probe, HANDOFF_VALIDATE_TIMEOUT_MS, null);
}

async function handleSecondInstanceHandoff(candidateExecPath: string): Promise<void> {
  try {
    const resolved = await probeHandoffTarget(candidateExecPath);
    if (quitting) {
      launchVisibility.activate();
      return;
    }
    const target = classifyResolvedHandoffTarget(app.getVersion(), resolved);
    if (target === null) {
      launchVisibility.activate();
      return;
    }
    if (updates?.status() === 'ready') {
      launchVisibility.activate();
      await showStagedUpdateNotice(target.version);
      return;
    }
    const snapshot = supervisor?.snapshot();
    const activity = classifyInstanceActivity({
      supervisorState: snapshot?.state,
      health: snapshot?.health,
      openTurns: broker?.openTurns() ?? 0,
    });
    launchVisibility.activate();
    const prompt = formatVersionHandoffPrompt({
      appName: APP_NAME,
      currentVersion: app.getVersion(),
      incomingVersion: target.version,
      execPath: target.execPath,
      activity,
    });
    const options = {
      type: 'question' as const,
      title: prompt.title,
      message: prompt.message,
      detail: prompt.detail,
      buttons: prompt.buttons,
      defaultId: prompt.defaultId,
      cancelId: prompt.cancelId,
    };
    await app.whenReady();
    if (quitting) return;
    if (updates?.status() === 'ready') {
      await showStagedUpdateNotice(target.version);
      return;
    }
    const win = controlPanel?.current() ?? null;
    const { response } =
      win !== null && win.isVisible()
        ? await dialog.showMessageBox(win, options)
        : await dialog.showMessageBox(options);
    if (response === 1 && !quitting) {
      if (updates?.status() === 'ready') {
        await showStagedUpdateNotice(target.version);
        return;
      }
      const rechecked = await probeHandoffTarget(target.execPath);
      if (quitting) return;
      if (updates?.status() === 'ready') {
        await showStagedUpdateNotice(target.version);
        return;
      }
      if (rechecked === null || !isSameHandoffTarget(rechecked, target)) {
        console.warn(
          `[mlx] handoff target changed or is no longer valid; keeping current instance (${target.execPath})`,
        );
        return;
      }
      launchVisibility.requestHandoff(rechecked);
      app.quit();
    }
  } catch (error) {
    console.error('[mlx] handoff prompt:', error);
  }
}

function wire(): void {
  // DO NOT rewrite as a top-level `await app.whenReady()`. It DEADLOCKS: Electron
  // waits for the ESM main module to finish evaluating before it emits `ready`,
  // so awaiting `ready` at module scope waits on an event that cannot fire until
  // the await returns. Verified on Electron 43.2.0 — the process hangs with no
  // output and has to be SIGTERMed. The `void` is deliberate.
  //
  // `.then(bootstrap).catch(…)`, NOT `.then(bootstrap, onRejected)`. The
  // two-argument form only observes a rejection from `whenReady()` itself —
  // which is resolve-only, so that handler could never run — and lets every
  // fault inside `bootstrap` escape as an unhandled rejection. Electron's
  // default handler shows a dialog and does NOT exit, so a bootstrap that
  // threw before the tray existed left an invisible process only Activity
  // Monitor could kill. `.then(bootstrap)` adopts bootstrap's promise, so the
  // `.catch` sees faults from both.
  void app
    .whenReady()
    .then(bootstrap)
    .catch((error: unknown) => {
      console.error('[mlx] failed to start:', error);
      app.exit(1);
    });

  app.on('second-instance', (_event, _argv, _cwd, additionalData) => {
    if (quitting || handoffInFlight || pendingHandoffProbes > 0) {
      launchVisibility.activate();
      return;
    }
    const candidate = shouldInspectSecondInstance(
      {
        execPath: process.execPath,
        packaged: app.isPackaged,
        windowsStore: isWindowsStoreRuntime(),
      },
      additionalData,
    );
    if (candidate === null) {
      launchVisibility.activate();
      return;
    }
    handoffInFlight = true;
    void handleSecondInstanceHandoff(candidate.execPath).finally(() => {
      handoffInFlight = false;
    });
  });

  // This handler must exist and must NOT quit. Electron's default, when nothing
  // is subscribed, is to quit once the last window closes — which for a menubar
  // app means closing the Control Panel window kills the tray and the sidecar with
  // it, and on Windows/Linux with the status icon disabled would also let a renderer
  // crash (`render-process-gone` -> `created.destroy()`) shut down active inference
  // or remote host sharing. Intentional closes without a tray quit via
  // `onCloseWithoutTray`.
  app.on('window-all-closed', () => {
    // Deliberately empty: intentional closes without a tray quit via `onCloseWithoutTray`.
  });

  app.on('activate', () => {
    // Finder re-activates an already-running accessory app rather than spawning
    // a second instance. Ignoring this when the Dock icon is hidden leaves a live
    // process with no window and no way for the user's explicit open gesture to
    // succeed.
    launchVisibility.activate();
  });

  app.on('will-quit', releaseSingleInstanceOwnership);

  app.on(
    'before-quit',
    createQuitHandler({
      beginShutdown: () => {
        // Set before closing windows so their close handler allows a real exit.
        quitting = true;
        // Before the remote manager ends: a phone must not keep a request that ends with the app.
        notices?.dispose();
        personal?.dispose();
        power?.dispose();
        // Before the settings flush: a Cloudflare turn off that goes on meanwhile must not send its delete.
        remoteManager?.beginQuit();
        updates?.stop();
        agentUpdates?.stop();
        launchVisibility.beginShutdown();
      },
      shutdown,
      deadlineMs: DESKTOP_QUIT_DEADLINE_MS,
      installUpdate: (completeQuit) => updates?.installOnQuit(completeQuit) ?? false,
      shouldRelaunch: () => launchVisibility.takeRelaunchRequest(),
      relaunch: () => {
        const approvedTarget = launchVisibility.takeHandoffTarget();
        releaseSingleInstanceOwnership();
        if (approvedTarget !== null) {
          app.relaunch({ execPath: approvedTarget.execPath, args: [] });
        } else {
          app.relaunch({ args: argsAfterRestart(process.argv) });
        }
      },
      quit: () => app.quit(),
      exitBlocked: () => pendingHandoffProbes > 0,
      // Children and settings are drained by now; SIGKILL is the one exit that
      // does not wait for the stuck request.
      forceExit: () => process.kill(process.pid, 'SIGKILL'),
      report: (error) => console.error('[mlx] shutdown:', error),
    }),
  );
}

/** The packaged app's Gmail client (`google-client.ts`); null in dev, where the shell's variables pass through. */
function bundledGoogleClient(): Record<string, string> | null {
  if (!app.isPackaged) return null;
  try {
    const values = parseGoogleClientFile(readFileSync(join(process.resourcesPath, GOOGLE_CLIENT_FILE), 'utf8'));
    return values === null ? null : googleClientEnv(values);
  } catch {
    return null;
  }
}

/** Portato's public Cloudflare OAuth client: the bundled file in the packaged app, the shell's variable in dev. */
function cloudflareClientId(): string | null {
  if (!app.isPackaged) return cloudflareClientFromEnv(process.env);
  try {
    return parseCloudflareClientFile(readFileSync(join(process.resourcesPath, CLOUDFLARE_CLIENT_FILE), 'utf8'));
  } catch {
    return null;
  }
}

async function bootstrap(): Promise<void> {
  const isDarwin = process.platform === 'darwin';
  const isLinux = process.platform === 'linux';
  const windowsStore = isWindowsStoreRuntime();
  const smoke = isSmokeRun();
  const observeSmoke = smoke ? createSmokeObserver({ log: (line) => console.log(line), quit: () => app.quit() }) : null;

  // Captured as well as passed: AppPaths derives per-file locations from it
  // but keeps no handle to the directory, and the CA bundle needs one.
  const userData = app.getPath('userData');
  paths = resolveAppPaths({
    appPath: app.getAppPath(),
    resourcesPath: process.resourcesPath,
    packaged: app.isPackaged,
    userData,
    home: homedir(),
    platform: process.platform,
    arch: process.arch,
  });

  // Synchronously, before the first await: a window created by anything that
  // races ahead of us (an `activate` at launch) would otherwise load `app://`
  // with no handler installed and fail as a blank frame.
  installAppProtocol(paths.wwwRoot);

  // Kicked off here, awaited where the CONTROL PANEL env is assembled below:
  // the platform trust-store read (keychain `security` calls on macOS, the
  // OpenSSL store paths on Linux) overlaps settings/update setup instead of
  // adding to startup latency. See system-ca.ts for what this fixes
  // (TLS-inspecting networks) and why the child can only receive it at fork.
  const extraCaBundle = prepareExtraCaBundle({
    platform: process.platform,
    dir: userData,
    exec: securityText,
    inheritedPath: process.env.NODE_EXTRA_CA_CERTS,
  });

  // An accessory app has no menu bar of its own, but the standard roles still
  // carry the Edit key equivalents the Control Panel window needs — a text field with no
  // Cmd+C is the first thing a user notices. It also gives the Dock-visible mode
  // a real application menu instead of Electron's default.
  const appSubmenu: MenuItemConstructorOptions[] = [
    { role: 'about' },
    ...(windowsStore
      ? []
      : [
          { id: 'app-update', ...presentUpdate('disabled'), click: updateApp },
          { id: 'agent-update', ...presentAgentUpdate('idle'), click: updateAgent },
        ]),
    ...(isDarwin
      ? [
          { type: 'separator' as const },
          { role: 'services' as const },
          { type: 'separator' as const },
          { role: 'hide' as const },
          { role: 'hideOthers' as const },
          { role: 'unhide' as const },
        ]
      : []),
    { type: 'separator' },
    { role: 'quit' },
  ];
  Menu.setApplicationMenu(
    Menu.buildFromTemplate([
      {
        label: app.name,
        submenu: appSubmenu,
      },
      fileMenuTemplate((_item, focused, event) => {
        const current = controlPanel?.current() ?? null;
        if (current !== null && focused === current) {
          controlPanel?.closeOrHide(Boolean(event?.triggeredByAccelerator));
        } else if (focused instanceof BrowserWindow && !focused.isDestroyed()) {
          focused.close();
        }
      }),
      { role: 'editMenu' },
      // Dev access is gated (menu-policy.ts): an unpackaged run or
      // `MLX_DEVTOOLS=1` adds Reload / Toggle Developer Tools to the View menu.
      viewMenuTemplate(!app.isPackaged || process.env.MLX_DEVTOOLS === '1'),
      { role: 'windowMenu' },
    ] as MenuItemConstructorOptions[]),
  );

  const loaded = await loadSettings(paths.settingsFile);
  if (quitting) return;
  settings = loaded.settings;
  if (loaded.problem !== null) {
    console.warn(
      `[mlx] settings ${loaded.source}: ${loaded.problem}` +
        (loaded.quarantined === null ? '' : ` (moved to ${loaded.quarantined})`),
    );
  }
  if (loaded.repaired.length > 0) {
    console.warn(`[mlx] settings reset to defaults for: ${loaded.repaired.join(', ')}`);
  }

  if (isDarwin && app.dock !== undefined) {
    const dock = app.dock;
    let keepFrontOnHide = false;
    dockPolicy = createDockPolicyController({
      isVisible: () => dock.isVisible(),
      show: () => dock.show(),
      hide: () => {
        const win = controlPanel?.current() ?? null;
        keepFrontOnHide = win !== null && win.isVisible() && win.isFocused();
        dock.hide();
      },
      onHidden: () => {
        // Hiding the Dock icon on macOS can drop activation and bury the active
        // Settings window behind other apps; keep it in front when it was focused.
        if (keepFrontOnHide && !quitting) controlPanel?.show();
        keepFrontOnHide = false;
      },
      now: () => performance.now(),
      schedule: (fn, ms) => {
        const timer = setTimeout(fn, ms);
        // Must never be the reason the process is still alive during quit.
        timer.unref();
        return () => clearTimeout(timer);
      },
    });
  }
  applyDockPolicy(effectiveShowInDock(settings));

  // Packaging stamps this flag before signing. app.isPackaged alone also
  // accepts local unsigned bundles, which Squirrel cannot safely update.
  let autoUpdates = false;
  if (app.isPackaged && !windowsStore) {
    try {
      const manifest = JSON.parse(await readFile(join(app.getAppPath(), 'package.json'), 'utf-8')) as {
        autoUpdates?: unknown;
      };
      autoUpdates = manifest.autoUpdates === true;
    } catch (error) {
      console.error('[mlx] could not read update configuration:', error);
    }
  }
  if (quitting) return;
  const updateEnabled = canAutoUpdate({
    packaged: app.isPackaged,
    enabled: autoUpdates,
    platform: process.platform,
    arch: process.arch,
    version: app.getVersion(),
    windowsStore,
  });
  // Linux is notify-only: the feed is checked, and the tray links the release page for `apt install`.
  const linuxFeed = isLinux && updateEnabled ? new LinuxFeedUpdater() : null;
  updates = createDesktopUpdater({
    enabled: updateEnabled,
    native: isDarwin ? new electronUpdater.MacUpdater() : (linuxFeed ?? createNoopUpdateClient()),
    squirrel: isDarwin ? autoUpdater : { on: () => {} },
    ...(isLinux ? { notifyOnly: true, isSystemSupported: () => true } : {}),
    systemVersion: process.getSystemVersion(),
    onChange: refreshUpdates,
    requestQuit: () => app.quit(),
    report: (error) => console.error('[mlx] update:', error),
  });

  // The agent binary ships from the grok-build fork on its own release
  // cadence, outside the app bundle's update feed. Check/install go through
  // `mlx agent update` in a utilityProcess — MAIN must never wait on the
  // network — and the downloaded binary lands in the managed cache
  // (~/.mlx-node/bin), which shadows the bundled one on the next launch.
  // Disabled in Microsoft Store builds (Policy 10.2.2 / 10.2.5: no self-update
  // or downloading external executable binaries).
  agentUpdates = windowsStore
    ? null
    : createAgentUpdater({
        run: (args) => runAgentUpdateCli(paths?.cliEntry ?? '', args),
        onChange: refreshAgentUpdates,
        report: (error) => console.error('[mlx] agent update:', error),
      });

  supervisor = createSupervisor({
    entry: paths.sidecarEntry,
    traceDir: paths.traceDir,
    // The `child_process` transport exists for the tests and as the escape hatch
    // if the GPU watchdog ever bites; production is a utilityProcess.
    transport: utilityChildTransport,
    // Passed in rather than applied here. `@mlx-node/server/host/env-policy` is
    // the addon-free leaf of that package; its `/host` entry statically imports
    // `@mlx-node/lm` and maps the 233 MB native addon into whatever process
    // evaluates it, which is the one thing MAIN must never do.
    enginePolicyEnv: engineEnvFor(LAUNCHER_ENGINE_POLICY),
    // `NAPI_RS_NATIVE_LIBRARY_PATH` is in here, and fork time is the only moment
    // it can be set: `packages/core/index.cjs` reads it inside `requireNative()`,
    // which runs while `@mlx-node/lm` is being imported at the sidecar entry's
    // module scope. Writing it from MAIN afterwards is a no-op that looks like it
    // worked.
    env: sidecarEnvOverrides({
      nativeAddon: paths.nativeAddon,
      nativeRuntimeDir: paths.nativeRuntimeDir,
      nvrtcHeadersDir: paths.nvrtcHeadersDir,
      modelsDir: settings.modelsDir,
    }),
  });

  const stateWriter = createSupervisorStateWriter(supervisorStateFilePath());
  supervisorStateWriter = stateWriter;
  // The first state emits no event: without this write a launch that does not auto-start leaves no snapshot, and
  // the Engine page, the one place to start the engine, shows no Start.
  stateWriter.write(projectSupervisorState(supervisor.snapshot(), process.pid, Date.now()));
  supervisor.on((event) => {
    if (event.type === 'state') {
      tray?.update(event.snapshot);
      stateWriter.write(projectSupervisorState(event.snapshot, process.pid, Date.now()));
      return;
    }
    if (event.type === 'ready') {
      // Standby loads its model now. One crash in a row can have any cause; after two the load itself may be it.
      if (supervisor !== null && supervisor.snapshot().streak <= 1) {
        supervisor.request({ op: 'wake' }).catch((error: unknown) => console.error('[mlx] standby:', error));
      }
      return;
    }
    if (event.type === 'crashed') {
      // For a class-(c) failure — a C++ throw unwinding across an `extern "C"`
      // shim, which makes Rust `abort()` — the stderr line is the only
      // diagnostic that exists; the exit code says nothing.
      console.error(`[mlx] inference crashed: ${event.exit.reason}`);
      for (const line of event.exit.stderrTail.slice(-10)) console.error(`[mlx]   ${line}`);
      return;
    }
    if (event.type === 'gave-up') {
      console.error(`[mlx] ${event.message}`);
      return;
    }
    if (event.type === 'quarantined') {
      console.error(
        `[mlx] quarantine: ${event.refused} request(s) in flight at two inference crashes in a row refused until inference is started again`,
      );
      return;
    }
    if (event.type === 'lying') {
      // The one failure with no other symptom: `/health` says ok, no JS error,
      // no HTTP error, and the output is wrong.
      console.error(`[mlx] native error swallowed in ${event.error.context}: ${event.error.detail}`);
    }
  });

  const cliConfig: DesktopCliConfig = {
    executable: process.execPath,
    entry: paths.cliEntry,
    nativeAddon: paths.nativeAddon,
    nativeRuntimeDir: paths.nativeRuntimeDir,
    nvrtcHeadersDir: paths.nvrtcHeadersDir,
    modelsDir: settings.modelsDir,
  };
  if (!windowsStore) {
    // Failure is surfaced on Coding Agents; command setup must not stop the app.
    // Skipped in Microsoft Store builds because `prepare()` runs `delegate --help`,
    // which can trigger an external agent binary download.
    void createCliLauncher(cliConfig)
      .prepare()
      .catch((error: unknown) => console.error('[mlx] command setup:', error));
  }

  // Whole-operation deadline: on macOS each `security`/`plutil` call is
  // individually bounded (10 s), but up to four run sequentially inside the
  // export, so a pathologically hung keychain stack could stall the window,
  // broker and tray behind ~40 s of subprocess waits; on Linux the reads are
  // local files, bounded only by the filesystem. Past the deadline we proceed
  // without the optional bundle — the pre-fix behavior — rather than delay
  // first paint.
  const CA_BUNDLE_DEADLINE_MS = 10_000;
  const TIMED_OUT = 'timed-out';
  const extraCaBundleResult = await Promise.race([
    extraCaBundle,
    new Promise<typeof TIMED_OUT>((resolve) => setTimeout(() => resolve(TIMED_OUT), CA_BUNDLE_DEADLINE_MS)),
  ]);
  if (extraCaBundleResult === TIMED_OUT) {
    console.warn('[mlx] system CA export exceeded its deadline; continuing without it');
  }
  const extraCaBundlePath = extraCaBundleResult === TIMED_OUT ? null : extraCaBundleResult;
  if (quitting) return;

  const ledgerDir = join(resolveMlxNodeHome(), 'ledger');
  const startMs = Math.round(performance.timeOrigin);
  const ledger = createPanelLedger({
    dir: ledgerDir,
    pid: process.pid,
    ppid: process.ppid,
    ver: app.getVersion().toLowerCase(),
    startMs,
    now: () => Date.now(),
    mono: () => performance.now(),
    log: (line) => console.error(line),
  });
  panelLedger = ledger;
  void sweepLedger(ledgerDir, Date.now(), ledgerFileName(startMs, process.pid));

  const helperEnv = onePasswordHelperEnv(process.env, process.platform, app.getVersion(), INTEGRATION_VERSION_ENV);
  const onePasswordHost = createOnePasswordHost({
    spawn: electronOnePasswordSpawn({
      entry: paths.onePasswordEntry,
      env: helperEnv,
      onLog: (line) => console.error(`[mlx] 1password helper: ${line}`),
    }),
    now: () => Date.now(),
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    log: (line) => console.error(line),
    // A Remove: the account's Peek fills end before the host ends its reveals.
    forgot: (account) => peekSignin.forgot(account),
    probeSwitch: createSwitchProbe({
      platform: process.platform,
      uid: process.getuid?.bind(process),
      run: runLaunchctl,
    }),
  });
  onePassword = onePasswordHost;
  const peekSignin = createPeekSignin({
    helper: (request, cancel) => onePasswordHost.call(request, cancel),
    now: () => Date.now(),
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    push: pushSnapshot,
    pushField,
    log: (line) => console.error(line),
    openApp: () => openOnePasswordApp((url) => shell.openExternal(url)),
  });

  const loginItem = createLoginItem({
    platform: process.platform,
    installed: app.isPackaged && !windowsStore && !smoke,
    argv: process.argv,
    app,
  });
  const powerWatch = createPowerWatch({
    idleSeconds: () => powerMonitor.getSystemIdleTime(),
    onBattery: () => powerMonitor.isOnBatteryPower(),
    listens: () => settings.personalOn && broker?.running() === true,
    send: (presence) => broker?.sendPresence(presence),
    delay,
  });
  power = powerWatch;
  const personalMain = createPersonalMain({
    isOn: () => settings.personalOn,
    keepOn: (personalOn) => {
      if (quitting) return;
      settings = { ...settings, personalOn };
      scheduleSave();
    },
    askToNotify,
    start: () => {
      if (!quitting) broker?.start();
    },
    send: (command) => broker?.sendPersonalCommand(command) === true,
    keepAwake: (on) => keepAwake.set('personal', on && !quitting),
    changed: refreshTray,
    delay,
  });
  personal = personalMain;

  broker = createControlPanelBroker<WebContents>({
    ...electronBrokerDeps({
      entry: paths.controlPanelEntry,
      env: buildControlPanelEnv({
        baseEnv: process.env,
        modelsDir: settings.modelsDir,
        ledgerDir,
        traceDir: paths.traceDir,
        windowsStore,
        extraCaBundlePath,
        desktopCli: JSON.stringify(cliConfig),
        googleClient: bundledGoogleClient(),
      }),
      onLog: (stream, line) => {
        if (stream === 'stderr') console.error(`[mlx] control panel: ${line}`);
      },
    }),
    report: (event) => {
      observeSmoke?.(event);
      if (event.type === 'brokered') return;
      if (event.type === 'control-panel-gave-up') personal?.panelGaveUp();
      console.error(`[mlx] control panel ${event.type}:`, event);
    },
    engine: (action) => {
      if (quitting || supervisor === null) return;
      if (action === 'start' && remoteManager?.getState().active.mode === 'remote-engine') {
        console.log('[mlx] inference start ignored while Remote Engine mode is active');
        return;
      }
      console.log(`[mlx] inference ${action}: asked from the Engine page`);
      const done = action === 'start' ? supervisor.start() : supervisor.stop();
      void done.catch(reportInferenceFailure);
    },
    appUpdate: (action) => {
      if (quitting) return;
      if (action === 'seen') updateNotice?.seen();
      else if (action === 'check') updates?.check();
      else if (action === 'restart') updates?.restartAndInstall();
      else openReleasePage();
    },
    reveal: {
      downloadsDir: () => app.getPath('downloads'),
      isFile: (path) => {
        try {
          return lstatSync(path).isFile();
        } catch {
          return false;
        }
      },
      show: (path) => {
        if (!quitting) shell.showItemInFolder(path);
      },
      images: {
        dir: () => join(resolveMlxNodeHome(), 'images'),
        isFolder: (path) => {
          try {
            return lstatSync(path).isDirectory();
          } catch {
            return false;
          }
        },
        open: (path) => {
          if (quitting) return;
          void shell.openPath(path).then((error) => {
            if (error !== '') console.error('[mlx] could not open the pictures folder:', error);
          });
        },
      },
    },
    gmail: {
      open: (url) => {
        if (quitting) return;
        void shell.openExternal(url).catch((error: unknown) => {
          console.error('[mlx] could not open the Google sign-in page:', error);
        });
      },
      focus: () => {
        if (!quitting) controlPanel?.show();
      },
    },
    imessage: {
      open: (url) => {
        if (quitting) return;
        void shell.openExternal(url).catch((error: unknown) => {
          console.error('[mlx] could not open the iMessage privacy settings pane:', error);
        });
      },
      focus: () => {
        if (!quitting) controlPanel?.show();
      },
    },
    remoteCall: (request) => {
      if (remoteManager === null) {
        return Promise.resolve({
          ok: false,
          status: 503,
          code: 'E_UNAVAILABLE',
          message: 'Remote access is not initialized yet.',
        });
      }
      return remoteManager.handleAction(request as RemoteActionRequest);
    },
    // The window is made after the broker; until then no window can host an agent tab.
    agentTabs: {
      call: (id, request) =>
        controlPanel === null
          ? Promise.resolve({
              reply: { ok: false, code: 'no-window', reason: null, page: null, walk: null },
              admitted: false,
              tab: null,
            })
          : controlPanel.agentTabs.call(id, request),
      abort: (id) => controlPanel?.agentTabs.abort(id),
      childGone: () => controlPanel?.agentTabs.childGone(),
      snapshot: () => controlPanel?.agentTabs.snapshot() ?? [],
    },
    onePassword: (request, cancel) => onePasswordHost.call(request, cancel),
    tokenLinks: () =>
      remoteManager?.getState().savedHosts.flatMap((host) => (host.tokenLink === null ? [] : [host.tokenLink])) ?? [],
    peek: (request) => peekSignin.call(request),
    notice: (event) => notices?.event(event),
    noticesGone: () => notices?.childGone(),
    personal: (control) => personal?.control(control),
    personalGone: () => personal?.panelGone(),
    presence: () => powerWatch.now(),
    record: (row) => ledger.record(row),
  });

  remoteManager = createRemoteManager({
    remoteDir: join(userData, 'remote'),
    secretBox: createSafeStorageSecretBox(safeStorage),
    openExternal: (url) => shell.openExternal(url),
    focusApp: () => {
      if (!quitting) controlPanel?.show();
    },
    cloudflareClientId: cloudflareClientId(),
    pushFetch: (input, init) => net.fetch(input instanceof URL ? input.href : input, init),
    onePassword: (request, cancel) => onePasswordHost.call(request, cancel),
    getInferenceTarget: () => {
      const snap = supervisor?.snapshot();
      const authToken = supervisor?.connectionToken();
      if (snap === undefined || snap.url === null || authToken === undefined || authToken === null) {
        return null;
      }
      return { url: snap.url, authToken };
    },
    getEngineState: () => engineOffOf(supervisor?.snapshot().state ?? 'stopped'),
    openHostControlPort: async () => {
      if (quitting || broker === null) return null;
      const port = await broker.openRemotePort();
      if (port === null) return null;
      if (quitting) {
        try {
          port.close();
        } catch {
          // Already closed during quit.
        }
        return null;
      }
      return bindMainPort(port);
    },
    attachRemoteControlRenderer: (connector) => {
      controlPanel?.setExternalRenderer(true);
      broker?.setExternalRenderer(connector);
    },
    restoreLocalRenderer: () => {
      broker?.setExternalRenderer(null);
      controlPanel?.setExternalRenderer(false);
    },
    onRemoteEngineModeChange: async (active) => {
      if (active) {
        await supervisor?.stop().catch(reportInferenceFailure);
        return;
      }
      if (supervisor?.snapshot().state === 'stopped') autoStartInference();
    },
    onHostSharingChange: (running) => {
      keepAwake.set('sharing', running && !quitting);
    },
    onStateChange: (state) => {
      broker?.sendRemoteState(state);
      refreshTray();
    },
    onPairRequest: (request) => {
      if (quitting) return;
      if (controlPanel?.current()?.isFocused() === true && broker?.running() === true) return;
      if (Notification.isSupported()) {
        const self = remoteManager === null ? 'device' : deviceKindNoun(remoteManager.getState().deviceKind);
        const notification = new Notification({
          title: `${request.deviceName} wants to pair with this ${self}`,
          body: `From ${request.address}. Approve or deny it in ${APP_NAME}.`,
        });
        notification.on('click', () => controlPanel?.show());
        notification.on('close', () => {
          if (shownPairNotification === notification) shownPairNotification = null;
        });
        shownPairNotification = notification;
        sendNotification(notification);
      }
      app.dock?.bounce('informational');
    },
  });
  broker.sendRemoteState(remoteManager.getState());

  controlPanel = createControlPanelWindowManager({
    preload: paths.controlPanelPreload,
    framePreload: paths.framePreload,
    peekSignin,
    windowIcon: paths.windowIcon,
    bounds: () => settings.controlPanelWindow,
    workAreas: () => screen.getAllDisplays().map((display): Rect => display.workArea),
    isQuitting: () => quitting,
    hideOnClose: livesWithoutWindow,
    onCloseWithoutTray: () => app.quit(),
    statusIcon: {
      get: () => settings.showStatusIcon,
      set: setShowStatusIcon,
    },
    notifications: {
      get: () => settings.notifications,
      set: (notifications) => {
        if (quitting) return;
        settings = { ...settings, notifications };
        scheduleSave();
      },
      isBlocked: () => noticeBlock.isBlocked(),
      openSystemSettings: () => {
        const url = noticeSettingsUrl(process.platform);
        if (quitting || url === null) return;
        void shell.openExternal(url).catch((error: unknown) => {
          console.error('[mlx] could not open the notification settings of the system:', error);
        });
      },
    },
    background: {
      get: () => ({ openAtLogin: loginItem.state(), closingQuits: !livesWithoutWindow() }),
      setOpenAtLogin: (on) => {
        if (!quitting) loginItem.set(on);
      },
    },
    onWindowChange: () => {
      notices?.windowChanged();
      if (!quitting && controlPanel?.current()?.isFocused() === true) noticeBlock.check();
    },
    onBounds: (bounds: WindowBounds) => {
      settings = { ...settings, controlPanelWindow: bounds };
      scheduleSave();
    },
    // The renderer asked, so mint it a channel. Pull, not push: a transferred
    // port is consumed once, and a reload gets a fresh one because the old one
    // died with the old page.
    onControlPanelReady: (contents) => {
      broker?.attach(contents);
    },
    onAgentTabEvent: (event) => broker?.sendBrowserEvent(event),
  });
  if (loginItem.startedThisProcess() && settings.personalOn && livesWithoutWindow()) launchVisibility.quietLaunch();
  launchVisibility.ready(controlPanel);

  notices = createNoticeRouter({
    settings: () => settings.notifications,
    ownApp: () => controlPanel?.showsOwnApp() === true,
    windowFocused: () => {
      const window = controlPanel?.current() ?? null;
      return window !== null && window.isVisible() && window.isFocused();
    },
    windowPage: () => {
      const url = controlPanel?.current()?.webContents.getURL() ?? '';
      return URL.canParse(url) ? new URL(url).pathname : null;
    },
    running: () => broker?.running() === true,
    idleSeconds: () => powerMonitor.getSystemIdleTime(),
    notify: showSystemNotice,
    show: () => controlPanel?.show(),
    open: (target) => controlPanel?.open(target),
    answer: (messageId, answer) => personalMain.answer(messageId, answer),
    push: remoteManager.push,
    now: () => Date.now(),
    delay,
    report: (error) => console.error('[mlx] notices:', error),
  });
  powerMonitor.on('lock-screen', () => {
    notices?.locked();
    powerWatch.locked();
    controlPanel?.screenGone();
  });
  powerMonitor.on('unlock-screen', () => {
    notices?.unlocked();
    powerWatch.unlocked();
  });
  powerMonitor.on('suspend', () => {
    powerWatch.slept();
    controlPanel?.screenGone();
  });
  powerMonitor.on('resume', () => powerWatch.woke());
  powerMonitor.on('on-ac', () => powerWatch.batteryChanged());
  powerMonitor.on('on-battery', () => powerWatch.batteryChanged());

  const noticePath = updateNoticeFile(resolveMlxNodeHome());
  updateNotice = createUpdateNotice({
    mode: windowsStore ? 'store' : !updateEnabled ? 'none' : isLinux ? 'notify' : 'install',
    read: () => ({
      status: updates?.status() ?? 'disabled',
      version: updates?.version() ?? null,
      percent: updates?.progress() ?? null,
    }),
    load: () => readAnnounced(noticePath),
    save: (version) => writeAnnounced(noticePath, version),
    windowFocused: () => controlPanel?.current()?.isFocused() === true && broker?.running() === true,
    systemSupported: () => Notification.isSupported(),
    notify: ({ title, body }) => {
      const notification = new Notification({ title, body });
      notification.on('click', () => controlPanel?.show());
      notification.on('close', () => {
        if (shownNotification === notification) shownNotification = null;
      });
      shownNotification = notification;
      sendNotification(notification);
    },
    publish: (state) => broker?.publishAppUpdate(state),
    now: () => Date.now(),
    report: (error) => console.error('[mlx] update notice:', error),
  });
  void updateNotice.start();

  const copyClientCommand = (build: (endpoint: string, token: string) => string): void => {
    const endpoint = supervisor?.snapshot().url;
    const token = supervisor?.connectionToken();
    // The menu items are disabled unless running, but a crash between the
    // render and the click is entirely possible — and half a command on the
    // clipboard is worse than none.
    if (endpoint === undefined || endpoint === null || token === undefined || token === null) return;
    // Electron 44 made `clipboard.writeText` async. An unhandled rejection here
    // is a crash dialog in a packaged app, so it gets the same treatment as
    // every other fire-and-forget promise in this file.
    void clipboard.writeText(build(endpoint, token)).catch((error: unknown) => {
      console.error('[mlx] clipboard:', error);
    });
  };

  const trayIcon = paths.trayIcon;
  buildTray = () =>
    createTray({
      iconPath: trayIcon,
      showInDock: () => settings.showInDock,
      appUpdate: windowsStore
        ? () => null
        : () => presentUpdate(updates?.status() ?? 'disabled', updates?.progress(), updates?.availableVersion()),
      agentUpdate: windowsStore
        ? () => null
        : () => presentAgentUpdate(agentUpdates?.status() ?? 'idle', agentUpdates?.latest() ?? null),
      remoteStatus: () => (remoteManager === null ? null : formatRemoteTrayStatus(remoteManager.getState())),
      personal: () => presentPersonal(personalMain.view(), Date.now()),
      actions: {
        personal: (command) => personalMain.command(command),
        openControlPanel: () => controlPanel?.show(),
        copyClaudeConnectCommand: () => copyClientCommand(claudeConnectCommand),
        copyCodexConnectCommand: () => copyClientCommand(codexConnectCommand),
        setShowInDock: (next: boolean) => {
          settings = { ...settings, showInDock: next };
          applyDockPolicy(effectiveShowInDock(settings));
          scheduleSave();
          refreshTray();
        },
        quit: () => {
          app.quit();
        },
        updateApp,
        updateAgent,
      },
    });
  applyStatusIconPolicy(settings.showStatusIcon);
  if (!smoke) {
    updates.start();
    agentUpdates?.start();
    // Personal works with no window to ask for the Control Panel.
    if (settings.personalOn) {
      askToNotify();
      broker.start();
    }
  }

  try {
    const initialRemoteState = await remoteManager.init();
    broker.sendRemoteState(initialRemoteState);
    refreshTray();
  } catch (error) {
    console.error('[mlx] remote manager init failed:', error);
  }
  if (quitting) return;

  autoStartInference();
  // Materialise defaults whenever there was no usable file. Otherwise settings
  // exist only in memory until the user happens to move the window or toggle a
  // preference, and a crash before then silently loses the recovered state.
  // `unreadable` is excluded on purpose: we could not read that file, so we do
  // not get to replace it.
  if (loaded.source === 'missing' || loaded.source === 'corrupt') scheduleSave();
}

/** The engine starts with or without a model. Not in a smoke run: it proves the app starts, and maps no addon. */
function autoStartInference(): void {
  if (quitting || isSmokeRun() || !settings.autoStartInference || supervisor === null) return;
  if (remoteManager?.getState().active.mode === 'remote-engine') return;
  void supervisor.start().catch(reportInferenceFailure);
}

/** Closing the window leaves the app running, with another way to open it. */
function livesWithoutWindow(): boolean {
  return shouldHideOnClose(process.platform, settings.showStatusIcon);
}

/** A timer that never keeps the process alive during quit. */
function delay(fn: () => void, ms: number): () => void {
  const timer = setTimeout(fn, ms);
  timer.unref();
  return () => clearTimeout(timer);
}

function formatRemoteTrayStatus(state: RemoteState): string | null {
  if (!state.available) return null;
  if (state.active.mode === 'remote-control') {
    const name = state.active.hostName ?? state.active.hostAddress ?? 'remote host';
    const suffix = state.active.status === 'connected' ? '' : ` (${state.active.status})`;
    return `Remote Control: ${name}${suffix}`.slice(0, 72);
  }
  if (state.active.mode === 'remote-engine') {
    const name = state.active.hostName ?? state.active.hostAddress ?? 'remote host';
    const suffix = state.active.status === 'connected' ? '' : ` (${state.active.status})`;
    return `Remote Engine: ${name}${suffix}`.slice(0, 72);
  }
  if (state.host.running) {
    const modeLabel = state.host.mode === 'control' ? 'Remote Control' : 'Inference';
    const count = state.host.activeConnections;
    const suffix = count > 0 ? ` (${String(count)} connected)` : '';
    return `Sharing: ${modeLabel}${suffix}`.slice(0, 72);
  }
  return null;
}

function refreshTray(): void {
  if (supervisor === null) return;
  tray?.update(supervisor.snapshot());
}

function openReleasePage(): void {
  const available = updates?.status() === 'available' ? updates.availableVersion() : null;
  if (available === null) return;
  void shell.openExternal(releasePageUrl(available)).catch((error: unknown) => {
    console.error('[mlx] update:', error);
  });
}

function updateApp(): void {
  if (quitting) return;
  const available = updates?.status() === 'available' ? updates.availableVersion() : null;
  if (available !== null) {
    void shell.openExternal(releasePageUrl(available)).catch((error: unknown) => {
      console.error('[mlx] update:', error);
    });
  } else if (updates?.status() === 'ready') updates.restartAndInstall();
  else updates?.check();
}

function updateAgent(): void {
  if (quitting) return;
  if (agentUpdates?.status() === 'available') agentUpdates.install();
  else agentUpdates?.check();
}

function refreshUpdates(): void {
  const item = Menu.getApplicationMenu()?.getMenuItemById('app-update');
  if (item !== null && item !== undefined) {
    const presentation = presentUpdate(updates?.status() ?? 'disabled', updates?.progress());
    item.label = presentation.label;
    item.enabled = presentation.enabled;
  }
  refreshTray();
  updateNotice?.changed();
}

/** macOS asks the person once, when Portato first touches the notifications. Any later call changes nothing. */
function askToNotify(): void {
  if (process.platform === 'darwin') Notification.isSupported();
}

/** Every notification leaves here: what becomes of it is all that tells whether the system lets Portato show any. */
function sendNotification(notification: Notification): void {
  notification.on('show', () => noticeBlock.shown());
  notification.on('failed', (_event, error) => {
    console.error('[mlx] could not show a notification:', error);
    noticeBlock.failed(error);
  });
  noticeBlock.sent();
  notification.show();
}

/** The notice router keeps the result, and with it the notification and its click handler. */
function showSystemNotice(notice: SystemNotice): { close(): void } | null {
  if (!Notification.isSupported()) return null;
  const notification = new Notification({
    id: notice.id,
    title: notice.title,
    body: notice.body,
    silent: notice.silent,
    ...(notice.sticky && process.platform !== 'darwin' ? { timeoutType: 'never' as const } : {}),
    // Many Linux desktops draw no buttons. There a click on the notification opens the message.
    ...(notice.buttons.length === 0 || process.platform === 'linux'
      ? {}
      : { actions: notice.buttons.map(({ label }) => ({ type: 'button' as const, text: label })) }),
  });
  notification.on('action', ({ actionIndex }) => notice.buttons[actionIndex]?.onPress());
  notification.on('click', () => notice.onClick());
  notification.on('failed', () => notice.onFailed());
  sendNotification(notification);
  return {
    close: () => {
      notification.close();
      if (process.platform === 'darwin') Notification.remove(notice.id);
    },
  };
}

function refreshAgentUpdates(): void {
  const item = Menu.getApplicationMenu()?.getMenuItemById('agent-update');
  if (item !== null && item !== undefined) {
    const presentation = presentAgentUpdate(agentUpdates?.status() ?? 'idle', agentUpdates?.latest() ?? null);
    item.label = presentation.label;
    item.enabled = presentation.enabled;
  }
  refreshTray();
}

/**
 * `mlx agent update` inside a utilityProcess — Node-mode child, so `cli.js`
 * runs directly. `--check` prints the status JSON on its last stdout line;
 * install prints human text. The output collection (waiting for stdio to
 * close, parsing the status) lives in `agent-updates.ts` so this file stays
 * Electron plumbing only.
 */
function runAgentUpdateCli(cliEntry: string, args: string[]): Promise<AgentUpdateCheck> {
  const child = utilityProcess.fork(cliEntry, ['agent', 'update', ...args], {
    stdio: 'pipe',
    serviceName: 'mlx-agent-update',
  });
  return collectAgentUpdateResult(child, args.includes('--check'));
}

/**
 * The supervisor already reports every failure through the tray; a rejected
 * `start()` only adds the reason. Swallowing it would leave an unhandled
 * rejection, which in a packaged app is a crash dialog with no context.
 */
function reportInferenceFailure(error: unknown): void {
  console.error('[mlx] inference:', error);
}

function applyStatusIconPolicy(show: boolean): void {
  if (show) {
    if (tray === null && buildTray !== null) {
      tray = buildTray();
      refreshTray();
    }
    return;
  }
  if (tray !== null) {
    tray.dispose();
    tray = null;
  }
}

function setShowStatusIcon(next: boolean): void {
  if (quitting || settings.showStatusIcon === next) return;
  settings = { ...settings, showStatusIcon: next };
  applyStatusIconPolicy(next);
  applyDockPolicy(effectiveShowInDock(settings));
  scheduleSave();
  if (shouldQuitAfterDisablingStatusIcon(process.platform, next, controlPanel?.isHiddenByClose() === true)) {
    app.quit();
  }
}

function applyDockPolicy(show: boolean): void {
  // Menubar-only by default. The Dock icon is opt-in because the app's whole
  // resting state is a supervisor and an icon — there is no document to return
  // to, and `app.dock.show()` makes the choice reversible without a relaunch,
  // which `LSUIElement` alone does not.
  dockPolicy?.apply(show);
}

function scheduleSave(): void {
  saveDirty = true;
  if (saveTimer !== null) return;
  saveTimer = setTimeout(() => {
    saveTimer = null;
    void flushSettings();
  }, SETTINGS_SAVE_DEBOUNCE_MS);
  // Must never be the reason the process is still alive during quit.
  saveTimer.unref();
}

/**
 * Flush pending settings, serialized against any write already in flight.
 *
 * Two writes must never overlap: `saveSettings` names its temp file after the
 * pid alone, so a second concurrent write reuses the same path and the loser's
 * `rename` fails ENOENT. Measured over 300 rounds of two overlapping saves,
 * that produced a spurious "could not save settings" every time and silently
 * kept the OLDER value 2.5% of the time.
 *
 * Returning `saveInFlight` when there is nothing new is what lets `shutdown()`
 * await a write the debounce timer started microseconds earlier — the timer
 * clears `saveDirty` before its I/O, so a plain early return told shutdown the
 * work was done while it was still in the syscall.
 */
function flushSettings(): Promise<void> {
  if (!saveDirty || paths === null) return saveInFlight;
  saveDirty = false;
  const file = paths.settingsFile;
  // Snapshot: the queued write must persist what made it dirty, not whatever
  // `settings` happens to hold once the queue reaches it.
  const snapshot = settings;
  saveInFlight = saveInFlight.then(async () => {
    try {
      await saveSettings(file, snapshot);
    } catch (error) {
      // A settings write that fails is a lost preference, not a reason to
      // refuse to quit.
      console.error('[mlx] could not save settings:', error);
    }
  });
  return saveInFlight;
}

async function shutdown(): Promise<void> {
  if (saveTimer !== null) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }
  dockPolicy?.dispose();
  dockPolicy = null;
  await flushSettings();
  keepAwake.dispose();
  controlPanel?.dispose();
  buildTray = null;
  tray?.dispose();
  tray = null;
  onePassword?.dispose();
  // All awaited, and in parallel: CONTROL PANEL's shutdown drains in-flight downloads
  // so a partial multi-GB `.staging` tree is not orphaned, INFERENCE's frees its temp
  // root, and Remote Manager closes the PQ TLS gateway, mDNS sockets, and remote proxy.
  // Serialising them would spend multiple grace periods against one whole-app quit deadline.
  await Promise.all([remoteManager?.dispose(), broker?.dispose(), supervisor?.dispose()]);
  panelLedger?.close();
  await supervisorStateWriter?.dispose();
}
