import * as PopoverPrimitive from '@radix-ui/react-popover';
import { useRef, type ReactElement, type ReactNode, type RefObject } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { Popover, PopoverContent } from '../../arc/popover/popover';
import { ScrollArea } from '../../arc/scroll-area/scroll-area';
import styles from './context-window.module.css';

export interface ContextPopoverProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** The ring that opens the panel: the anchor while it is drawn, and where focus goes back. */
  ring: RefObject<HTMLElement | null>;
  /** Where the panel hangs while the ring is not drawn (the end of the tools row). */
  fallback: RefObject<HTMLElement | null>;
  /** Takes focus on close when the ring is not drawn. */
  focusFallback: () => void;
  /** On close, focus goes to the fallback (the message box) even while the ring is drawn. */
  preferFallback?: boolean;
  children: ReactNode;
}

/** The ring is in the page and not hidden by the narrow-box rule. */
function shown(node: HTMLElement | null): node is HTMLElement {
  return node !== null && node.isConnected && getComputedStyle(node).display !== 'none';
}

/**
 * The Context panel's popover, 40rem wide and no taller than the room above the anchor (the body scrolls), opening
 * upward with its right edge on the ring; while the ring is hidden it hangs from the fallback. On open, focus goes to
 * the scroll region, not the first control, so no legend row is lit; Tab then reaches the first legend row and
 * Shift+Tab wraps to the last control. Esc and a press outside close it (a press on the ring too: Radix closes on the
 * click, after the ring's own toggle); focus goes back to the ring (or the fallback's) unless the panel's own action
 * moved it elsewhere.
 */
export function ContextPopover(props: ContextPopoverProps): ReactElement {
  const panel = useRef<HTMLDivElement | null>(null);
  const viewport = useRef<HTMLDivElement | null>(null);
  const anchor = useRef({
    getBoundingClientRect: (): DOMRect => {
      const ring = props.ring.current;
      if (shown(ring)) return ring.getBoundingClientRect();
      return props.fallback.current?.getBoundingClientRect() ?? new DOMRect();
    },
  });
  return (
    <Popover open={props.open} onOpenChange={props.onOpenChange}>
      <PopoverPrimitive.Anchor virtualRef={anchor} />
      <PopoverContent
        ref={panel}
        side="top"
        align="end"
        aria-label={CHAT.history.context}
        className={styles.popover}
        onOpenAutoFocus={(event) => {
          // The region is the scope's first tabbable, so Shift+Tab wraps inside. From the box, focus would leave and close it.
          const region = viewport.current;
          if (region === null) return;
          event.preventDefault();
          region.focus({ preventScroll: true });
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          const active = document.activeElement;
          if (active !== null && active !== document.body && panel.current?.contains(active) !== true) return;
          const ring = props.ring.current;
          if (props.preferFallback !== true && shown(ring)) ring.focus();
          else props.focusFallback();
        }}
      >
        <ScrollArea
          label={CHAT.history.context}
          className={styles.scroll}
          viewportClassName={styles.viewport}
          viewportRef={viewport}
        >
          {props.children}
        </ScrollArea>
      </PopoverContent>
    </Popover>
  );
}
