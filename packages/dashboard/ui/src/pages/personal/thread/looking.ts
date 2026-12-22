import { useEffect, useState } from 'react';

/** Without a sign for this long nobody is there. The app counts the same for its notifications. */
export const AWAY_MS = 120_000;
const SIGNS = ['pointerdown', 'pointermove', 'keydown', 'wheel', 'touchstart'] as const;

export interface Looking {
  /** Somebody is at the window, it is in front, and no sheet or dialog covers `box`. */
  isLooking: (box?: Element) => boolean;
  /** Called when somebody came back to the window. */
  onBack: (listener: () => void) => () => void;
}

const DIALOG = '[role="dialog"], [role="alertdialog"]';

/** A popover of a button is a dialog too, but covers no page. */
const holdsDialog = (node: Element): boolean =>
  !node.hasAttribute('data-radix-popper-content-wrapper') &&
  (node.matches(DIALOG) || node.querySelector(DIALOG) !== null);

/**
 * A sheet and a dialog stand beside the page in the body. Their marks on the page behind them do not reach everything:
 * they leave out what has a live region in it, and what comes later.
 */
const isCovered = (box: Element): boolean =>
  box.closest('[inert], [aria-hidden="true"]') !== null ||
  [...document.body.children].some((node) => !node.contains(box) && holdsDialog(node));

/** Calls back when a sheet or a dialog opens over `box` or closes again. */
export function onCover(box: Element, listener: () => void): () => void {
  let wasCovered = isCovered(box);
  const observer = new MutationObserver(() => {
    if (isCovered(box) === wasCovered) return;
    wasCovered = !wasCovered;
    listener();
  });
  for (let node: Element | null = box; node !== null; node = node.parentElement) {
    observer.observe(node, {
      attributes: true,
      attributeFilter: ['inert', 'aria-hidden'],
      childList: node === document.body,
    });
  }
  return () => observer.disconnect();
}

/** Whether the user looks at this page: a window that is open on an empty desk shows a card to nobody. */
export function useLooking(): Looking {
  const [looking] = useState(() => {
    // They opened the page a moment ago.
    let signAt = Date.now();
    let place = '';
    const listeners = new Set<() => void>();
    const isHere = (): boolean =>
      document.visibilityState === 'visible' && document.hasFocus() && Date.now() - signAt < AWAY_MS;
    const tell = (): void => {
      for (const listener of listeners) listener();
    };
    const onSign = (event: Event): void => {
      if (event.type === 'pointermove') {
        // Under a pointer that rests, a page that scrolls can look like a move.
        const { screenX, screenY } = event as PointerEvent;
        const now = `${screenX} ${screenY}`;
        if (now === place) return;
        place = now;
      }
      const wasAway = Date.now() - signAt >= AWAY_MS;
      signAt = Date.now();
      if (wasAway) tell();
    };
    const onFocus = (): void => {
      signAt = Date.now();
      tell();
    };
    return {
      isLooking: (box?: Element) => isHere() && (box === undefined || !isCovered(box)),
      onBack: (listener: () => void) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      listen: () => {
        const quiet = { capture: true, passive: true } as const;
        for (const type of SIGNS) window.addEventListener(type, onSign, quiet);
        window.addEventListener('focus', onFocus);
        document.addEventListener('visibilitychange', tell);
        return () => {
          for (const type of SIGNS) window.removeEventListener(type, onSign, quiet);
          window.removeEventListener('focus', onFocus);
          document.removeEventListener('visibilitychange', tell);
        };
      },
    };
  });
  useEffect(() => looking.listen(), [looking]);
  return looking;
}
