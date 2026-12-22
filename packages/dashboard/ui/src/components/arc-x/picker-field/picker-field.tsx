// Adapted from the Arc item date-picker (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { ChevronDown } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useId, useRef, type KeyboardEvent, type ReactElement, type ReactNode } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { Popover, PopoverContent, PopoverTrigger } from '../../arc/popover/popover';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './picker-field.module.css';
import { reveal } from './reveal';

export interface PickerFieldProps {
  label: string;
  /** 16 px, before the value. */
  icon: ReactNode;
  /** The value as the field shows it, or null when it is not set. */
  text: string | null;
  /** Shown while it is not set: "Pick a date". */
  placeholder: string;
  disabled: boolean;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** What takes the focus as the panel opens. */
  focusFirst: (panel: HTMLElement) => HTMLElement | null;
  onClear: () => void;
  /** Adds "Done" at the end of the bottom row. */
  onDone?: () => void;
  panelClassName?: string;
  children: ReactNode;
}

const FOCUSABLE = 'button, [tabindex]';

/** The first and last element of the panel that Tab reaches. */
function tabStops(panel: HTMLElement): { first?: HTMLElement; last?: HTMLElement } {
  const stops = Array.from(panel.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
    (node) => node.tabIndex >= 0 && !node.matches(':disabled') && node.closest('[inert]') === null,
  );
  return { first: stops[0], last: stops[stops.length - 1] };
}

/**
 * A field that opens a panel under it: the look of `Select`, for a value that a list cannot hold. Escape, Tab past an
 * end and a press outside close the panel.
 */
export function PickerField(props: PickerFieldProps): ReactElement {
  const still = useStaticMotion();
  const labelId = useId();
  const valueId = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const open = props.open && !props.disabled;
  const shown = props.text ?? props.placeholder;

  const onPanelKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key !== 'Tab' || panel.current === null) return;
    const { first, last } = tabStops(panel.current);
    if (document.activeElement !== (event.shiftKey ? first : last)) return;
    // Before Radix, which would go around to the other end.
    event.preventDefault();
    event.stopPropagation();
    props.onOpenChange(false);
  };

  return (
    <div className={styles.field}>
      <span id={labelId} className={styles.label}>
        {props.label}
      </span>
      <Popover open={open} onOpenChange={props.onOpenChange}>
        <PopoverTrigger
          ref={trigger}
          type="button"
          className={styles.trigger}
          disabled={props.disabled}
          aria-labelledby={`${labelId} ${valueId}`}
          onKeyDown={(event) => {
            if (event.key !== 'ArrowDown' || open) return;
            event.preventDefault();
            props.onOpenChange(true);
          }}
        >
          <span className={styles.icon} aria-hidden="true">
            {props.icon}
          </span>
          <span id={valueId} className={styles.srOnly}>
            {shown}
          </span>
          <span className={styles.value} aria-hidden="true">
            <AnimatePresence initial={false}>
              <motion.span
                key={shown}
                data-empty={props.text === null ? '' : undefined}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={still ? { duration: motionTokens.duration.instant } : motionTokens.spring.snappy}
              >
                {shown}
              </motion.span>
            </AnimatePresence>
          </span>
          <ChevronDown className={styles.chevron} size={16} strokeWidth={1.75} aria-hidden="true" />
        </PopoverTrigger>
        <PopoverContent
          ref={panel}
          className={cn(styles.panel, props.panelClassName)}
          inert={!open}
          aria-labelledby={labelId}
          onKeyDownCapture={onPanelKeyDown}
          onOpenAutoFocus={(event) => {
            const node = panel.current === null ? null : props.focusFirst(panel.current);
            if (node === null) return;
            event.preventDefault();
            node.focus({ preventScroll: true });
            // The panel has its place and its height only with the next frame.
            requestAnimationFrame(() => {
              if (panel.current !== null) reveal(panel.current, node);
            });
          }}
          onCloseAutoFocus={(event) => {
            // A press on another control keeps the focus there; anywhere else it comes back to the field.
            event.preventDefault();
            const active = document.activeElement;
            if (active === null || active === document.body || panel.current?.contains(active) === true) {
              trigger.current?.focus({ preventScroll: true });
            }
          }}
        >
          {props.children}
          <div className={styles.bottom}>
            <Button size="sm" variant="ghost" type="button" disabled={props.text === null} onClick={props.onClear}>
              {CHAT.genui.clear}
            </Button>
            {props.onDone === undefined ? null : (
              <Button size="sm" variant="secondary" type="button" onClick={props.onDone}>
                {CHAT.genui.done}
              </Button>
            )}
          </div>
        </PopoverContent>
      </Popover>
    </div>
  );
}
