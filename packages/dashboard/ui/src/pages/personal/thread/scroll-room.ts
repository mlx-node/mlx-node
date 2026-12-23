import { type RefObject, useEffect } from 'react';

/** The soft edge of the status line, and the ring around what has the focus. */
const TOP_GAP = 20;
/** "Jump to latest" stands above the message box. */
const BOTTOM_GAP = 48;

/**
 * Tab goes to things that stand under the status line or under the message box, and the browser counts them as in view:
 * they are moved out from under it.
 */
export function useFocusRoom(
  root: HTMLElement | null,
  column: HTMLElement | null,
  { top, bottom }: { top: RefObject<HTMLElement | null>; bottom: RefObject<HTMLElement | null> },
): void {
  useEffect(() => {
    if (root === null || column === null) return;
    let isTab = false;
    const onKey = ({ key, type }: KeyboardEvent): void => {
      isTab = type === 'keydown' && key === 'Tab';
    };
    const onFocus = ({ target }: FocusEvent): void => {
      if (!isTab || !(target instanceof HTMLElement)) return;
      // After the browser scrolled to it, where it did.
      requestAnimationFrame(() => {
        const upper = top.current;
        const lower = bottom.current;
        if (upper === null || lower === null || document.activeElement !== target) return;
        const box = target.getBoundingClientRect();
        const above = box.top - TOP_GAP - upper.getBoundingClientRect().bottom;
        const below = box.bottom + BOTTOM_GAP - lower.getBoundingClientRect().top;
        if (above < 0) root.scrollTop += above;
        else if (below > 0) root.scrollTop += Math.min(below, above);
      });
    };
    window.addEventListener('keydown', onKey, true);
    window.addEventListener('keyup', onKey, true);
    column.addEventListener('focusin', onFocus);
    return () => {
      window.removeEventListener('keydown', onKey, true);
      window.removeEventListener('keyup', onKey, true);
      column.removeEventListener('focusin', onFocus);
    };
  }, [root, column, top, bottom]);
}
