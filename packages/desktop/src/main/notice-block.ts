/**
 * Whether the system lets Portato show notifications. Electron has no call that tells it, so what became of the last
 * notification does: a refusal says no, and one that came up says yes. Electron-free.
 */

/** Windows reports a notification as shown first and refuses it a moment later. */
export const REFUSAL_MS = 2_000;

/** WPN_E_NOTIFICATION_DISABLED and WPN_E_NOTIFICATION_TYPE_DISABLED, as Electron writes them into its error. */
const WINDOWS_REFUSALS = ['-2143420143', '-2143420140'];

export interface NoticeBlockDeps {
  platform: NodeJS.Platform;
  /** {@link NoticeBlock.isBlocked} answers something else now. */
  changed(): void;
  /** Shows a notification that says that they work. */
  probe(): void;
  now(): number;
  /** `setTimeout`, returning its cancel. */
  delay(fn: () => void, ms: number): () => void;
}

export interface NoticeBlock {
  isBlocked(): boolean;
  /** A notification goes to the system, which answers with one of the next two. */
  sent(): void;
  shown(): void;
  failed(error: string): void;
  /** The person came to the window, maybe from the system's settings. Asks only a system that said no. */
  check(): void;
}

/** The system's own page for notifications; null where the system never says no. */
export function noticeSettingsUrl(platform: NodeJS.Platform): string | null {
  if (platform === 'darwin') return 'x-apple.systempreferences:com.apple.Notifications-Settings.extension';
  return platform === 'win32' ? 'ms-settings:notifications' : null;
}

/** macOS fails a plain notification only when the person does not allow it. Windows has other reasons too. */
function isRefusal(platform: NodeJS.Platform, error: string): boolean {
  if (platform === 'darwin') return true;
  return platform === 'win32' && WINDOWS_REFUSALS.some((code) => error.includes(code));
}

export function createNoticeBlock(deps: NoticeBlockDeps): NoticeBlock {
  let isBlocked = false;
  let sentAt = Number.NEGATIVE_INFINITY;
  let cancelClear: (() => void) | null = null;

  function stopClear(): void {
    cancelClear?.();
    cancelClear = null;
  }

  function set(next: boolean): void {
    if (isBlocked === next) return;
    isBlocked = next;
    deps.changed();
  }

  return {
    isBlocked: () => isBlocked,
    sent() {
      sentAt = deps.now();
    },
    shown() {
      if (!isBlocked) return;
      stopClear();
      cancelClear = deps.delay(() => {
        cancelClear = null;
        set(false);
      }, REFUSAL_MS);
    },
    failed(error) {
      stopClear();
      if (isRefusal(deps.platform, error)) set(true);
    },
    check() {
      // A notification that is on its way tells the same.
      if (isBlocked && deps.now() - sentAt >= REFUSAL_MS) deps.probe();
    },
  };
}
