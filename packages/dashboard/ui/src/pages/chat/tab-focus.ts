import { type RefObject, useEffect } from 'react';

const OVERLAY_SELECTOR =
  '[role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"], [data-radix-popper-content-wrapper]';

const INTERACTIVE_SELECTOR =
  'a[href], area[href], button, input, select, textarea, summary, audio[controls], video[controls], iframe, webview, [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]';

function isInteractiveElement(node: Element | null): boolean {
  if (node === null) return false;
  if (node === node.ownerDocument.body || node === node.ownerDocument.documentElement) return false;
  if (typeof HTMLElement !== 'undefined' && node instanceof HTMLElement && node.isContentEditable) return true;
  if (node.closest(INTERACTIVE_SELECTOR) !== null) return true;
  const tabbable = node.closest('[tabindex]');
  if (tabbable !== null) {
    const parsed = Number.parseInt(tabbable.getAttribute('tabindex') ?? '', 10);
    if (!Number.isNaN(parsed) && parsed >= 0) return true;
  }
  return false;
}

function hasOpenOverlay(doc: Document): boolean {
  for (const el of doc.querySelectorAll(OVERLAY_SELECTOR)) {
    if (el.closest('[hidden], [inert], [data-away]') === null) return true;
  }
  return false;
}

/**
 * Whether a plain `Tab` keydown should move focus to the chat composer instead of letting the browser tab normally.
 * Intercepts only from unfocused or non-interactive surfaces (`document.body`, `document.documentElement`,
 * `<main id="content" tabIndex={-1}>`, message text, or `tabindex="-1"` containers). Native `Tab` traversal is
 * preserved on all interactive controls (`SkipLink`, links, buttons, form controls, composer tools, `ComposerTray`
 * chips, docked activity rail controls, contenteditable regions, and custom `tabindex >= 0` widgets), inside
 * interaction cards or the web pane, and whenever a modal/menu/listbox/popover overlay is open.
 */
export function shouldFocusComposerOnTab(
  event: KeyboardEvent,
  composer: HTMLTextAreaElement | null,
  doc: Document = document,
): boolean {
  if (event.defaultPrevented) return false;
  if (event.key !== 'Tab' || event.shiftKey || event.metaKey || event.ctrlKey || event.altKey) return false;
  if (event.isComposing || event.keyCode === 229) return false;
  if (composer === null || !composer.isConnected || composer.disabled) return false;
  if (composer.closest('[hidden], [inert]') !== null) return false;
  const active = doc.activeElement;
  if (active === composer || event.target === composer) return false;
  const scope = event.target instanceof Element ? event.target : active;
  if (isInteractiveElement(scope) || isInteractiveElement(active)) return false;
  if (scope?.closest('[data-interaction-card], [data-web-pane]') != null) return false;
  if (active?.closest('[data-interaction-card], [data-web-pane]') != null) return false;
  if (hasOpenOverlay(doc)) return false;
  return true;
}

/** Moves focus to the chat composer on plain `Tab` while the Chat page is active and focus is on a non-interactive surface. */
export function useTabToComposer(composerRef: RefObject<HTMLTextAreaElement | null>, enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return;
    const onKeyDown = (event: KeyboardEvent): void => {
      const composer = composerRef.current;
      if (!shouldFocusComposerOnTab(event, composer, document)) return;
      event.preventDefault();
      composer?.focus({ preventScroll: true });
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [composerRef, enabled]);
}
