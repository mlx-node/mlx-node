// Adapted from the Arc item resizable-panels (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { animate, type AnimationPlaybackControls, type MotionValue, type Transition } from 'motion/react';
import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactElement,
} from 'react';

import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './pane-divider.module.css';

export interface PaneDividerProps {
  /** The width of the pane on the divider's right, in px. The divider sets it while it moves. */
  width: MotionValue<number>;
  /** The widths the pane may rest at. */
  min: number;
  max: number;
  /** Where a double-click returns. */
  defaultWidth: number;
  /** Let go this far past `min`, or flicked toward the edge, the pane hides. */
  hidePast: number;
  label: string;
  /** The id of the pane it resizes. */
  controls: string;
  /** The pane settled at a width the user chose; `reset` after a double-click. */
  onResize: (width: number, reset: boolean) => void;
  /** A drag or a flick past the minimum, or Enter. */
  onHide: () => void;
  /** True from the first move of a drag until it ends: a `<webview>` under the pointer would take its events. */
  onDragChange: (dragging: boolean) => void;
}

interface Drag {
  pointer: number;
  startX: number;
  start: number;
  moved: boolean;
  samples: Array<[time: number, x: number]>;
}

/** How far in px the pane can be pulled past a limit before it stops giving. */
const STRETCH = 44;
/** Keyboard steps in px; Shift takes the larger one. */
const STEP = 16;
const BIG_STEP = 64;
/** px/s toward the edge at release that hides the pane wherever it is. */
const FLICK = 1500;

const clamp = (value: number, min: number, max: number): number => Math.min(max, Math.max(min, value));
/** Past a limit every pixel costs more, like pulling against elastic. */
const rubber = (overshoot: number): number => (overshoot * STRETCH * 0.55) / (STRETCH + 0.55 * overshoot);
const band = (value: number, lo: number, hi: number): number =>
  value < lo ? lo - rubber(lo - value) : value > hi ? hi + rubber(value - hi) : value;
/** Short momentum projection: where a release at this velocity would carry the edge. */
const project = (velocity: number): number => ((velocity / 1000) * 0.99) / (1 - 0.99);

function velocityOf(samples: Array<[number, number]>, now: number): number {
  const recent = samples.filter(([time]) => now - time <= 90);
  const first = recent[0];
  const last = recent[recent.length - 1];
  if (first === undefined || last === undefined || recent.length < 2 || now - last[0] > 50) return 0;
  return last[0] > first[0] ? (last[1] - first[1]) / ((last[0] - first[0]) / 1000) : 0;
}

/**
 * The divider on a side pane's left edge: a one pixel line with an 8 px grab area. It follows the pointer 1:1,
 * resists past the limits and springs back to rest; a drag or flick far enough toward the edge hides the pane, a
 * double-click returns to the default width. A focusable separator: arrows resize (Shift for larger steps), Home and
 * End jump to the limits, Enter hides the pane, Escape during a drag puts it back.
 */
export function PaneDivider({
  width,
  min,
  max,
  defaultWidth,
  hidePast,
  label,
  controls,
  onResize,
  onHide,
  onDragChange,
}: PaneDividerProps): ReactElement {
  const still = useStaticMotion();
  const drag = useRef<Drag | null>(null);
  const running = useRef<AnimationPlaybackControls | null>(null);
  /** Repeated keys build on where the pane is heading, not on where the spring is this frame. */
  const heading = useRef<number | null>(null);
  const [active, setActive] = useState(false);
  const [now, setNow] = useState(() => Math.round(width.get()));

  useEffect(() => {
    setNow(Math.round(width.get()));
    return width.on('change', (value) => setNow(Math.round(value)));
  }, [width]);

  useEffect(
    () => () => {
      running.current?.stop();
    },
    [],
  );

  function stop(): void {
    running.current?.stop();
    running.current = null;
  }

  function settle(target: number, transition: Transition, reset = false): void {
    stop();
    heading.current = target;
    onResize(target, reset);
    if (still) {
      width.jump(target);
      heading.current = null;
      return;
    }
    running.current = animate(width, target, {
      ...transition,
      onComplete: () => {
        heading.current = null;
      },
    });
  }

  function end(dragging: boolean): void {
    drag.current = null;
    setActive(false);
    if (dragging) onDragChange(false);
  }

  function onPointerDown(event: ReactPointerEvent<HTMLDivElement>): void {
    if (drag.current !== null || (event.pointerType === 'mouse' && event.button !== 0)) return;
    event.preventDefault();
    stop();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {
      pointer: event.pointerId,
      startX: event.clientX,
      start: width.get(),
      moved: false,
      samples: [[event.timeStamp, event.clientX]],
    };
  }

  function onPointerMove(event: ReactPointerEvent<HTMLDivElement>): void {
    const current = drag.current;
    if (current === null || current.pointer !== event.pointerId) return;
    const dx = event.clientX - current.startX;
    if (!current.moved) {
      if (Math.abs(dx) < 2) return;
      current.moved = true;
      setActive(true);
      onDragChange(true);
    }
    width.set(band(current.start - dx, min, max));
    current.samples.push([event.timeStamp, event.clientX]);
    if (current.samples.length > 16) current.samples.shift();
  }

  function onPointerUp(event: ReactPointerEvent<HTMLDivElement>): void {
    const current = drag.current;
    if (current === null || current.pointer !== event.pointerId) return;
    end(current.moved);
    if (!current.moved) return;
    const raw = current.start - (event.clientX - current.startX);
    const velocity = velocityOf(current.samples, event.timeStamp);
    if (raw < min - hidePast || velocity >= FLICK || raw - project(velocity) < min - hidePast) {
      onHide();
      return;
    }
    settle(clamp(raw, min, max), motionTokens.spring.snappy);
  }

  /** A drag that ends with no pointerup (cancelled, or its capture lost) puts the pane back where it started. */
  function onPointerCancel(event: ReactPointerEvent<HTMLDivElement>): void {
    const current = drag.current;
    if (current === null || current.pointer !== event.pointerId) return;
    end(current.moved);
    if (current.moved) settle(clamp(current.start, min, max), motionTokens.spring.snappy);
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>): void {
    const current = drag.current;
    if (event.key === 'Escape' && current !== null) {
      event.preventDefault();
      end(current.moved);
      settle(clamp(current.start, min, max), motionTokens.spring.snappy);
      return;
    }
    if (current !== null) return;
    if (event.key === 'Enter') {
      event.preventDefault();
      onHide();
      return;
    }
    const from = clamp(heading.current ?? width.get(), min, max);
    const step = event.shiftKey ? BIG_STEP : STEP;
    let target: number | null = null;
    if (event.key === 'ArrowLeft') target = from + step;
    else if (event.key === 'ArrowRight') target = from - step;
    else if (event.key === 'Home') target = min;
    else if (event.key === 'End') target = max;
    if (target === null) return;
    event.preventDefault();
    settle(
      clamp(target, min, max),
      event.key.startsWith('Arrow') ? motionTokens.spring.snappy : motionTokens.spring.smooth,
    );
  }

  return (
    <div
      role="separator"
      tabIndex={0}
      aria-orientation="vertical"
      aria-label={label}
      aria-controls={controls}
      aria-valuenow={clamp(now, min, max)}
      aria-valuemin={min}
      aria-valuemax={max}
      className={styles.divider}
      data-active={active ? '' : undefined}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerCancel}
      onLostPointerCapture={onPointerCancel}
      onKeyDown={onKeyDown}
      onDoubleClick={() => settle(clamp(defaultWidth, min, max), motionX.spring.glide, true)}
    />
  );
}
