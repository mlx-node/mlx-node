import * as PopoverPrimitive from '@radix-ui/react-popover';
import { type ReactElement, useEffect, useMemo, useRef, useState } from 'react';

import { LinkActions } from '../components/arc-x/link-actions/link-actions';
import { MiddleText } from '../components/arc-x/middle-text/middle-text';
import { useBrowserInfo } from '../lib/browser-info';
import { displayHost, httpUrl } from '../lib/web-tools';
import { LINK_ACTIONS_SELECTOR, takeLinkClick, webViewAvailable } from '../lib/web-view';
import styles from './link-bar.module.css';
import { useScrollRoot } from './scroll-root';

/** Arc HoverCard's timing, so the bar and the GitHub card open and close alike. */
const OPEN_DELAY = 500;
const CLOSE_DELAY = 140;
/** Within this long of a bar closing, or while one is open, the next opens after {@link INTENT} and only fades. */
const SKIP_WINDOW = 300;
/** Even warm, a link waits this long, so a pointer crossing it on the way into the bar does not take the bar. */
const INTENT = 80;
/** px between the bar and the line of the link under the pointer. */
const GAP = 6;
/** px the pill starts before the link, so the host lines up near the link's first letter. */
const LEAD = -8;
const EDGE = 8;

interface Shown {
  id: number;
  anchor: HTMLAnchorElement;
  url: string;
  host: string;
  /** The line box of a wrapped link the bar sits on. */
  line: number;
  /** A bar was open or just closed: no rise, only the fade. */
  instant: boolean;
}

function boxDistance(rect: DOMRect, x: number, y: number): number {
  const dx = x < rect.left ? rect.left - x : x > rect.right ? x - rect.right : 0;
  const dy = y < rect.top ? rect.top - y : y > rect.bottom ? y - rect.bottom : 0;
  // A line above or below is always farther than any point on the pointer's own line.
  return dy * 10_000 + dx;
}

/** The index of the link's line box nearest the pointer. */
function lineAt(anchor: HTMLAnchorElement, x: number, y: number): number {
  const rects = anchor.getClientRects();
  let best = 0;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (let i = 0; i < rects.length; i += 1) {
    const rect = rects.item(i);
    if (rect === null) continue;
    const distance = boxDistance(rect, x, y);
    if (distance < bestDistance) {
      best = i;
      bestDistance = distance;
    }
  }
  return best;
}

/** The placement reference: one line box of the link, read live, so the bar follows a scroll. */
function lineAnchor(
  anchor: HTMLAnchorElement,
  line: number,
): { getBoundingClientRect(): DOMRect; contextElement: Element } {
  return {
    getBoundingClientRect: () => {
      const rects = anchor.getClientRects();
      return rects.item(Math.min(line, rects.length - 1)) ?? anchor.getBoundingClientRect();
    },
    contextElement: anchor,
  };
}

function elementOf(target: EventTarget | null): Element | null {
  return target instanceof Element ? target : null;
}

/**
 * The link bar: one per window, mounted once in the shell. Hovering a link that carries `LINK_ACTIONS` shows its host
 * and Peek, the browser and Copy in a pill above the line under the pointer; a click on such a link follows
 * `takeLinkClick`. Pointer only: keyboard users have the modifier keys and the native link menu. Never shows beside an
 * Arc HoverCard, nor outside the desktop app.
 */
export function LinkBar(): ReactElement | null {
  const scrollRoot = useScrollRoot();
  // Holds the browser's name and icon fresh for every link action, so no bar opens on the placeholder name.
  useBrowserInfo();
  const [shown, setShown] = useState<Shown | null>(null);
  const [open, setOpen] = useState(false);
  const closeRef = useRef<() => void>(() => undefined);

  useEffect(() => {
    let current: Shown | null = null;
    let nextId = 0;
    let closedAt = Number.NEGATIVE_INFINITY;
    let timer = 0;
    let pending: 'open' | 'close' | null = null;
    let pendingAnchor: HTMLAnchorElement | null = null;
    let pointerX = 0;
    let pointerY = 0;

    const clearTimer = (): void => {
      window.clearTimeout(timer);
      pending = null;
      pendingAnchor = null;
    };
    const warm = (): boolean => current !== null || performance.now() - closedAt < SKIP_WINDOW;
    const close = (): void => {
      clearTimer();
      if (current === null) return;
      current = null;
      closedAt = performance.now();
      setOpen(false);
    };
    const show = (anchor: HTMLAnchorElement): void => {
      clearTimer();
      const url = httpUrl(anchor.href);
      const cardOpen = document.querySelector('[data-hover-card="open"]') !== null;
      if (url === null || !anchor.isConnected || cardOpen || !webViewAvailable()) return;
      nextId += 1;
      current = {
        id: nextId,
        anchor,
        url: url.href,
        host: displayHost(url),
        line: lineAt(anchor, pointerX, pointerY),
        instant: warm(),
      };
      setShown(current);
      setOpen(true);
    };
    const scheduleOpen = (anchor: HTMLAnchorElement): void => {
      if (pending === 'open' && pendingAnchor === anchor) return;
      const delay = warm() ? INTENT : OPEN_DELAY;
      clearTimer();
      pending = 'open';
      pendingAnchor = anchor;
      timer = window.setTimeout(() => show(anchor), delay);
    };
    /** Also drops a pending open: the pointer is on neither the open link nor the bar. */
    const scheduleClose = (): void => {
      if (pending === 'close') return;
      clearTimer();
      if (current === null) return;
      pending = 'close';
      timer = window.setTimeout(close, CLOSE_DELAY);
    };
    const keep = (): void => {
      if (pending === 'close') clearTimer();
    };

    const onOver = (event: PointerEvent): void => {
      if (event.pointerType === 'touch') return;
      pointerX = event.clientX;
      pointerY = event.clientY;
      const target = elementOf(event.target);
      if (target?.closest('[data-link-bar]')) {
        keep();
        return;
      }
      // A GitHub link or any other HoverCard trigger: its card takes over at once.
      if (target?.closest('[data-hover-card]')) {
        close();
        return;
      }
      const anchor = target?.closest<HTMLAnchorElement>(LINK_ACTIONS_SELECTOR) ?? null;
      if (anchor === null) {
        scheduleClose();
        return;
      }
      if (current?.anchor === anchor) keep();
      else scheduleOpen(anchor);
    };
    const onOut = (event: PointerEvent): void => {
      // Leaving the window: no pointerover follows.
      if (event.pointerType === 'touch' || event.relatedTarget !== null) return;
      scheduleClose();
    };
    const onMove = (event: PointerEvent): void => {
      pointerX = event.clientX;
      pointerY = event.clientY;
    };
    const onClick = (event: MouseEvent): void => {
      if (event.defaultPrevented) return;
      const anchor = elementOf(event.target)?.closest<HTMLAnchorElement>(LINK_ACTIONS_SELECTOR) ?? null;
      if (anchor === null) return;
      close();
      takeLinkClick(event, anchor.href);
    };

    closeRef.current = close;
    document.addEventListener('pointerover', onOver);
    document.addEventListener('pointerout', onOut);
    document.addEventListener('pointermove', onMove, { passive: true });
    document.addEventListener('click', onClick);
    window.addEventListener('blur', close);
    return () => {
      clearTimer();
      closeRef.current = () => undefined;
      document.removeEventListener('pointerover', onOver);
      document.removeEventListener('pointerout', onOut);
      document.removeEventListener('pointermove', onMove);
      document.removeEventListener('click', onClick);
      window.removeEventListener('blur', close);
    };
  }, []);

  const virtualRef = useMemo(
    () => ({ current: shown === null ? null : lineAnchor(shown.anchor, shown.line) }),
    [shown],
  );

  if (shown === null) return null;
  const boundary = scrollRoot?.contains(shown.anchor) ? scrollRoot : undefined;
  return (
    <PopoverPrimitive.Root
      open={open}
      onOpenChange={(next) => {
        if (!next) closeRef.current();
      }}
    >
      <PopoverPrimitive.Anchor virtualRef={virtualRef} />
      <PopoverPrimitive.Portal>
        <PopoverPrimitive.Content
          key={shown.id}
          role="presentation"
          className={styles.bar}
          data-link-bar=""
          data-instant={shown.instant ? '' : undefined}
          side="top"
          align="start"
          sideOffset={GAP}
          alignOffset={LEAD}
          collisionBoundary={boundary}
          collisionPadding={EDGE}
          hideWhenDetached
          onOpenAutoFocus={(event) => event.preventDefault()}
          onCloseAutoFocus={(event) => event.preventDefault()}
          onMouseDown={(event) => event.preventDefault()}
        >
          <MiddleText className={styles.host} text={shown.host} />
          <span className={styles.rule} aria-hidden="true" />
          <LinkActions url={shown.url} onOpened={() => closeRef.current()} />
        </PopoverPrimitive.Content>
      </PopoverPrimitive.Portal>
    </PopoverPrimitive.Root>
  );
}
