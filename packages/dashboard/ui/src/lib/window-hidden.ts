/**
 * The desktop app's window went away (hidden or minimized) while the page stays alive. Not
 * `document.visibilitychange`: macOS also reports a window that another one covers as hidden.
 */

export const WINDOW_HIDDEN_MESSAGE = 'mlx:window-hidden';

/** Returns the unsubscribe. */
export function onWindowHidden(listener: () => void): () => void {
  const onMessage = (event: MessageEvent): void => {
    if (event.source !== window) return;
    const data: unknown = event.data;
    if (typeof data !== 'object' || data === null) return;
    if ((data as { type?: unknown }).type === WINDOW_HIDDEN_MESSAGE) listener();
  };
  window.addEventListener('message', onMessage);
  return () => window.removeEventListener('message', onMessage);
}
