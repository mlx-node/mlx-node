/**
 * What a click on a system notification opens. MAIN keeps it until the page says it took it, and sends it again each
 * time a page says it listens, so a click also works while the window still loads.
 */

export const OPEN_TARGET_MESSAGE = 'mlx:open-target';
export const OPEN_TARGET_READY_MESSAGE = 'mlx:open-target-ready';
export const OPEN_TARGET_TAKEN_MESSAGE = 'mlx:open-target-taken';

function pathOf(target: unknown): string | null {
  if (typeof target !== 'object' || target === null) return null;
  const { kind, id, message } = target as { kind?: unknown; id?: unknown; message?: unknown };
  if (kind === 'images') return '/images';
  if (kind === 'models') return '/models';
  if (kind === 'personal') {
    return typeof message === 'string' ? `/personal?m=${encodeURIComponent(message)}` : '/personal';
  }
  return kind === 'conversation' && typeof id === 'string' ? `/chat?c=${encodeURIComponent(id)}` : null;
}

/** `listener` gets the path in the app. Returns the unsubscribe. */
export function onOpenTarget(listener: (path: string) => void): () => void {
  const onMessage = (event: MessageEvent): void => {
    if (event.source !== window) return;
    const data: unknown = event.data;
    if (typeof data !== 'object' || data === null) return;
    const message = data as { type?: unknown; target?: unknown };
    if (message.type !== OPEN_TARGET_MESSAGE) return;
    const path = pathOf(message.target);
    if (path === null) return;
    window.postMessage({ type: OPEN_TARGET_TAKEN_MESSAGE }, '*');
    listener(path);
  };
  window.addEventListener('message', onMessage);
  window.postMessage({ type: OPEN_TARGET_READY_MESSAGE }, '*');
  return () => window.removeEventListener('message', onMessage);
}
