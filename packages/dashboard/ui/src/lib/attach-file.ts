/**
 * A file a Work message cannot carry goes by its path. The page cannot read a file's path: it posts the picked `File`
 * and the desktop preload answers with its path, and the host checks it (`GET /chat/work/attach-file`).
 */

import type { AttachFileReply } from '../../../src/chat/attachment-rule.js';
import { getJson } from './api';
import { isRemoteControlSession } from './remote';

/** Keep in sync with `packages/desktop/src/preload/index.cts`. */
export const FILE_PATH_MESSAGE = 'mlx:file-path';
export const FILE_PATH_FOUND_MESSAGE = 'mlx:file-path-found';

/** The preload answers at once; past this there is no desktop app. */
const FILE_PATH_TIMEOUT_MS = 2_000;

/** The host's answer; `none`: the file is not on a disk; `remote`: the agent runs on another device. */
export type FoundFile = AttachFileReply | 'none' | 'remote';

function filePath(file: File): Promise<string | null> {
  const requestId = crypto.randomUUID();
  return new Promise((resolve) => {
    const finish = (path: string | null): void => {
      window.removeEventListener('message', onMessage);
      clearTimeout(timer);
      resolve(path);
    };
    const onMessage = (event: MessageEvent): void => {
      if (event.source !== window) return;
      const data = event.data as { type?: unknown; requestId?: unknown; path?: unknown } | null;
      if (typeof data !== 'object' || data === null) return;
      if (data.type !== FILE_PATH_FOUND_MESSAGE || data.requestId !== requestId) return;
      finish(typeof data.path === 'string' && data.path !== '' ? data.path : null);
    };
    const timer = setTimeout(() => finish(null), FILE_PATH_TIMEOUT_MS);
    window.addEventListener('message', onMessage);
    window.postMessage({ type: FILE_PATH_MESSAGE, requestId, file }, '*');
  });
}

/** Finds a picked, pasted or dropped file on the host's disk. Throws when the host does not answer. */
export async function findFile(file: File): Promise<FoundFile> {
  if (isRemoteControlSession()) return 'remote';
  const path = await filePath(file);
  if (path === null) return 'none';
  // The host can change while the preload answers.
  if (isRemoteControlSession()) return 'remote';
  return getJson<AttachFileReply>(`/chat/work/attach-file?path=${encodeURIComponent(path)}`);
}
