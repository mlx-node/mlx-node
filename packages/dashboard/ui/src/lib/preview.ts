/**
 * A finished `html` or `svg` code block, shown running in a Peek tab. The page posts the code with a request id, the
 * desktop preload asks MAIN, and MAIN keeps the code in memory and answers with a `preview://<id>/` address that only
 * Peek's preview session can load. Outside the desktop app there is no preview.
 */

import { fenceWord } from './code-lang';

/** Keep in sync with `packages/desktop/src/main/window-policy.ts` and the desktop preload. */
export const PREVIEW_REQUEST_MESSAGE = 'mlx:preview-request';
export const PREVIEW_MESSAGE = 'mlx:preview';
export const PREVIEW_OPEN_MESSAGE = 'mlx:preview-open';

export type PreviewKind = 'html' | 'svg';

/** MAIN answers at once; past this the request is dropped. */
export const PREVIEW_TIMEOUT_MS = 5_000;

/** The preview a fence asks for by its first word: `html` and `htm` are a page, `svg` a drawing. */
export function previewKind(info: unknown): PreviewKind | null {
  const word = fenceWord(info);
  if (word === 'html' || word === 'htm') return 'html';
  return word === 'svg' ? 'svg' : null;
}

export interface PreviewAddress {
  id: string;
  url: string;
}

/** The id of `preview://<id>/`, or null. */
function addressOf(url: unknown): PreviewAddress | null {
  const prefix = 'preview://';
  if (typeof url !== 'string' || !url.startsWith(prefix) || !url.endsWith('/')) return null;
  const id = url.slice(prefix.length, url.length - 1);
  return id === '' || id.includes('/') ? null : { id, url };
}

/** MAIN's address for the code, or null (refused, no desktop app, timed out). */
export function requestPreview(
  kind: PreviewKind,
  code: string,
  timeoutMs: number = PREVIEW_TIMEOUT_MS,
): Promise<PreviewAddress | null> {
  const requestId = crypto.randomUUID();
  return new Promise((resolve) => {
    const finish = (address: PreviewAddress | null): void => {
      window.removeEventListener('message', onMessage);
      clearTimeout(timer);
      resolve(address);
    };
    const onMessage = (event: MessageEvent): void => {
      if (event.source !== window) return;
      const data: unknown = event.data;
      if (typeof data !== 'object' || data === null) return;
      const message = data as { type?: unknown; requestId?: unknown; url?: unknown };
      if (message.type !== PREVIEW_MESSAGE || message.requestId !== requestId) return;
      finish(addressOf(message.url));
    };
    const timer = setTimeout(() => finish(null), timeoutMs);
    window.addEventListener('message', onMessage);
    window.postMessage({ type: PREVIEW_REQUEST_MESSAGE, requestId, kind, code }, '*');
  });
}

/** MAIN writes the stored code to a temp file and opens it; the page names the preview and nothing else. */
export function openPreviewInBrowser(previewId: string): void {
  window.postMessage({ type: PREVIEW_OPEN_MESSAGE, previewId }, '*');
}
