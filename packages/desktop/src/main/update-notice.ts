/**
 * The update notice: once per version, when an update becomes ready (macOS `ready`, Linux notify-only `available`),
 * the user is told. With a Portato window focused the window shows a toast; otherwise MAIN shows a system
 * notification. The version told is kept in `~/.mlx-node/desktop/update-notice.json` (`{"version":1,"announced":"X"}`,
 * 0600), so a version is told once across restarts.
 *
 * It also builds the state MAIN posts to the Control Panel on every updater change. Electron-free: the window, the
 * notification and the file arrive through {@link UpdateNoticeDeps}.
 */

import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';

import { APP_NAME } from '../app-name.js';
import type { UpdateStatus } from './updates.js';

/** Kept equal to `AppUpdateState` in `packages/dashboard/src/app-update.ts`, which validates what the panel gets. */
export interface AppUpdateState {
  status: UpdateStatus;
  version: string | null;
  percent: number | null;
  mode: AppUpdateMode;
  /** The version the window toasts once; null when a system notification told it, or once the window saw it. */
  announce: string | null;
  checkedAt: number | null;
}

/**
 * `install`: the app downloads and installs (macOS). `notify`: it only says a version is out (Linux). `store`: the
 * Microsoft Store updates it. `none`: no updates.
 */
export type AppUpdateMode = 'install' | 'notify' | 'store' | 'none';

export type NoticeForm = 'window' | 'system';

export const NOTICE_COPY = {
  install: {
    title: (version: string): string => `${APP_NAME} ${version} is ready`,
    body: `Restart ${APP_NAME} to finish updating.`,
  },
  notify: {
    title: (version: string): string => `${APP_NAME} ${version} is out`,
    body: 'Get it from the release page.',
  },
} as const;

/** The window toasts when one of ours has focus and can hear it; else the system notification, if there is one. */
export function noticeForm(input: { windowFocused: boolean; systemSupported: boolean }): NoticeForm {
  return input.windowFocused || !input.systemSupported ? 'window' : 'system';
}

/** The version a notice is due for, or null: only a ready install or an available notify-only version. */
export function noticeVersion(mode: AppUpdateMode, status: UpdateStatus, version: string | null): string | null {
  if (version === null) return null;
  if (mode === 'install' && status === 'ready') return version;
  if (mode === 'notify' && status === 'available') return version;
  return null;
}

export function updateNoticeFile(mlxNodeHome: string): string {
  return join(mlxNodeHome, 'desktop', 'update-notice.json');
}

/** The version last told, or null for a missing or unreadable file. */
export async function readAnnounced(path: string): Promise<string | null> {
  try {
    const parsed = JSON.parse(await readFile(path, 'utf8')) as { version?: unknown; announced?: unknown };
    if (parsed.version !== 1 || typeof parsed.announced !== 'string') return null;
    const announced = parsed.announced;
    return announced.length > 0 && announced.length <= 32 ? announced : null;
  } catch {
    return null;
  }
}

export async function writeAnnounced(path: string, version: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  const temp = `${path}.${process.pid}.tmp`;
  await writeFile(temp, `${JSON.stringify({ version: 1, announced: version })}\n`, { mode: 0o600 });
  await rename(temp, path);
}

export interface UpdateNoticeDeps {
  mode: AppUpdateMode;
  /** The updater, read on every change. */
  read(): { status: UpdateStatus; version: string | null; percent: number | null };
  /** The file's version on start. */
  load(): Promise<string | null>;
  /** Writes are serialized here; a failed write is reported and changes nothing else. */
  save(version: string): Promise<void>;
  windowFocused(): boolean;
  systemSupported(): boolean;
  /** Show the system notification. */
  notify(notice: { title: string; body: string }): void;
  /** Post the state to the Control Panel. */
  publish(state: AppUpdateState): void;
  now(): number;
  report(error: unknown): void;
}

export interface UpdateNotice {
  /** Read the file, then publish the first state. Changes before it settles are published without a notice. */
  start(): Promise<void>;
  /** The updater changed: publish, and tell a newly due version once. */
  changed(): void;
  /** The window showed the toast: drop `announce`. */
  seen(): void;
  state(): AppUpdateState;
}

export function createUpdateNotice(deps: UpdateNoticeDeps): UpdateNotice {
  let loaded = false;
  let announced: string | null = null;
  let announce: string | null = null;
  let checkedAt: number | null = null;
  let lastStatus: UpdateStatus | null = null;
  let saving: Promise<void> = Promise.resolve();

  function state(): AppUpdateState {
    const { status, version, percent } = deps.read();
    return {
      status,
      version,
      percent: status === 'downloading' ? percent : null,
      mode: deps.mode,
      announce,
      checkedAt,
    };
  }

  function save(version: string): void {
    saving = saving.then(() => deps.save(version)).catch((error: unknown) => deps.report(error));
  }

  function changed(): void {
    const { status, version } = deps.read();
    if (lastStatus === 'checking' && status !== 'checking') checkedAt = deps.now();
    lastStatus = status;
    const due = noticeVersion(deps.mode, status, version);
    if (due === null) announce = null;
    else if (loaded && due !== announced) {
      // Saved only once delivered: the OS took the notification, or the window toasted it (`seen`).
      announced = due;
      const form = noticeForm({ windowFocused: deps.windowFocused(), systemSupported: deps.systemSupported() });
      if (form === 'window') announce = due;
      else {
        const copy = deps.mode === 'install' ? NOTICE_COPY.install : NOTICE_COPY.notify;
        try {
          deps.notify({ title: copy.title(due), body: copy.body });
          save(due);
        } catch (error) {
          deps.report(error);
          announce = due;
        }
      }
    }
    deps.publish(state());
  }

  return {
    async start(): Promise<void> {
      try {
        announced = await deps.load();
      } catch (error) {
        deps.report(error);
      }
      loaded = true;
      changed();
    },
    changed,
    seen(): void {
      if (announce === null) return;
      save(announce);
      announce = null;
      deps.publish(state());
    },
    state,
  };
}
