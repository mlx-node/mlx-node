/**
 * The native folder dialog, for a Work folder, the model files of Locate, a folder a Work message attaches, a local
 * skill folder, or a folder that Personal watches. The page cannot open one: it posts a request id and one fixed
 * purpose word, the desktop preload (or the dev harness bridge) asks MAIN, and the answer comes back as a window
 * message with the folder the user chose. The page cannot pick the path, the title or the dialog's options: MAIN holds
 * one fixed dialog per purpose. The server checks the folder again where it is used.
 */

import { getDraftHostScope, subscribeHostScope } from '../pages/chat/drafts';
import { isRemoteControlSession } from './remote';

/** Keep in sync with `packages/desktop/src/preload/index.cts` and `scripts/dev/bridge.ts`. */
export const PICK_FOLDER_MESSAGE = 'mlx:pick-folder';
export const FOLDER_PICKED_MESSAGE = 'mlx:folder-picked';

/** Keep in sync with `isFolderPurpose` in `packages/desktop/src/main/window-policy.ts`. */
export type FolderPurpose = 'work' | 'model' | 'attach' | 'skill' | 'watch';

/** The dialog waits for the user; past this the answer is "nothing chosen". */
export const PICK_FOLDER_TIMEOUT_MS = 600_000;

export type RemoteFolderPickerHandler = (purpose: FolderPurpose) => Promise<string | null>;

let remoteFolderPicker: RemoteFolderPickerHandler | null = null;

/** Register the in-app remote folder browser for Remote Control sessions. Returns an unregister cleanup. */
export function registerRemoteFolderPicker(fn: RemoteFolderPickerHandler): () => void {
  remoteFolderPicker = fn;
  return () => {
    if (remoteFolderPicker === fn) remoteFolderPicker = null;
  };
}

/** The folder the user chose, or null (cancelled, host switched, no desktop app, timed out). */
export function pickFolder(purpose: FolderPurpose, timeoutMs: number = PICK_FOLDER_TIMEOUT_MS): Promise<string | null> {
  const startScope = getDraftHostScope();
  if (isRemoteControlSession() && remoteFolderPicker !== null) {
    const picker = remoteFolderPicker;
    return new Promise((resolve) => {
      let settled = false;
      const finish = (path: string | null): void => {
        if (settled) return;
        settled = true;
        unsubscribeScope();
        resolve(path);
      };
      const unsubscribeScope = subscribeHostScope(() => {
        if (getDraftHostScope() !== startScope) finish(null);
      });
      void picker(purpose).then(
        (path) => finish(getDraftHostScope() === startScope ? path : null),
        () => finish(null),
      );
    });
  }
  const requestId = crypto.randomUUID();
  return new Promise((resolve) => {
    let settled = false;
    const finish = (path: string | null): void => {
      if (settled) return;
      settled = true;
      unsubscribeScope();
      window.removeEventListener('message', onMessage);
      clearTimeout(timer);
      resolve(path);
    };
    const unsubscribeScope = subscribeHostScope(() => {
      if (getDraftHostScope() !== startScope) finish(null);
    });
    const onMessage = (event: MessageEvent): void => {
      if (event.source !== window) return;
      const data: unknown = event.data;
      if (typeof data !== 'object' || data === null) return;
      const message = data as { type?: unknown; requestId?: unknown; path?: unknown };
      if (message.type !== FOLDER_PICKED_MESSAGE || message.requestId !== requestId) return;
      if (getDraftHostScope() !== startScope) {
        finish(null);
        return;
      }
      finish(typeof message.path === 'string' && message.path !== '' ? message.path : null);
    };
    const timer = setTimeout(() => finish(null), timeoutMs);
    window.addEventListener('message', onMessage);
    window.postMessage({ type: PICK_FOLDER_MESSAGE, requestId, purpose }, '*');
  });
}
