// Adapted from the Arc Pro component date-reel (not MIT); see components/arc/PROVENANCE.md.
import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type ReactElement,
  type Ref,
} from 'react';

import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import {
  advance,
  clamp,
  entryOf,
  HALF,
  held,
  land,
  mod,
  RADIUS,
  release,
  restingReel,
  rowOf,
  settled,
  SLOTS,
  snap,
  speedOf,
  springTo,
  TURN,
  WHEEL_REST,
  type Reel,
  type ReelSize,
} from './reel-motion';
import styles from './reels.module.css';

export interface ReelColumn extends ReelSize {
  /** The accessible name: "Hour". */
  label: string;
  /** The edge its rows stand on. */
  align: 'start' | 'end';
  /** Rows that Page Up and Page Down go. */
  page: number;
  text: (entry: number) => string;
}

export interface ReelsHandle {
  /** Stops every reel on its row. `turned`: a person moved one since the last `onRest`. */
  land(): { entries: number[]; turned: boolean };
}

export interface ReelsProps {
  /** The same columns for the life of the component; a new set needs a new `key`. */
  columns: readonly ReelColumn[];
  /** The entry of each column. A change from outside turns the reels to it. */
  value: readonly number[];
  /** Every reel stands still after a person moved one. A `value` that does not follow turns them back. */
  onRest: (entries: number[]) => void;
  /** Enter on a reel. */
  onEnter?: () => void;
  ref?: Ref<ReelsHandle>;
}

interface Drag {
  column: number;
  pointer: number;
  y: number;
  at: number;
  row: number;
  moved: boolean;
}

/** ms in which the next digit goes to the same value. */
const TYPING = 900;

/** "7" finds "07" as well as "7". */
function startsWithTyped(text: string, typed: string): boolean {
  const name = text.toLowerCase();
  return name.startsWith(typed) || (name[0] === '0' && name.slice(1).startsWith(typed));
}

/**
 * Curved reels side by side with one lens over their middle row. A drag, a flick, the wheel of the mouse, a click on a
 * row and the keys turn a reel; it keeps its speed and lands on a row.
 */
export function Reels({ columns, value, onRest, onEnter, ref }: ReelsProps): ReactElement {
  const still = useStaticMotion();
  const [reels] = useState<Reel[]>(() => value.map(restingReel));
  const nodes = useRef<(HTMLDivElement | null)[]>([]);
  const texts = useRef<string[][]>([]);
  const frame = useRef(0);
  const last = useRef(0);
  const turned = useRef(false);
  const drag = useRef<Drag | null>(null);
  const typed = useRef({ text: '', at: 0 });
  const wheelTimer = useRef(0);
  // The frame loop and the wheel listener outlive a render.
  const live = useRef({ columns, onRest, still });
  useLayoutEffect(() => {
    live.current = { columns, onRest, still };
  });
  const [rests, setRests] = useState(0);

  const entries = useCallback(
    (): number[] => reels.map((reel, c) => entryOf(Math.round(reel.at), live.current.columns[c]!)),
    [reels],
  );

  const paint = useCallback((): void => {
    live.current.columns.forEach((column, c) => {
      const node = nodes.current[c];
      const reel = reels[c];
      if (node === null || node === undefined || reel === undefined) return;
      const [, drum, lens] = node.children;
      const shown = (texts.current[c] ??= []);
      const middle = Math.round(reel.at);
      for (let slot = 0; slot < SLOTS; slot += 1) {
        const row = middle + slot - HALF;
        const back = drum?.children[slot];
        const front = lens?.children[slot];
        if (!(back instanceof HTMLElement) || !(front instanceof HTMLElement)) continue;
        const text = !column.loop && (row < 0 || row >= column.count) ? '' : column.text(entryOf(row, column));
        if (shown[slot] !== text) {
          shown[slot] = text;
          back.textContent = text;
          front.textContent = text;
        }
        const angle = (row - reel.at) * TURN;
        const facing = Math.cos(angle);
        if (facing <= 0) {
          back.style.opacity = '0';
          front.style.opacity = '0';
          continue;
        }
        // Rows that turn away also get smaller, as through a lens, so the far ones do not look stretched.
        const depth = 4 / (5 - facing);
        const transform = `translateY(calc(var(--reel-row) * ${(RADIUS * Math.sin(angle)).toFixed(4)})) scale(${depth.toFixed(4)}, ${(facing * depth).toFixed(4)})`;
        back.style.transform = transform;
        front.style.transform = transform;
        back.style.opacity = (facing ** 1.5).toFixed(3);
        front.style.opacity = '1';
      }
    });
  }, [reels]);

  const rest = useCallback((): void => {
    if (!turned.current) return;
    turned.current = false;
    live.current.onRest(entries());
    setRests((count) => count + 1);
  }, [entries]);

  const tick = useCallback(
    (now: number): void => {
      const seconds = Math.min(0.05, (now - (last.current || now)) / 1000);
      last.current = now;
      reels.forEach((reel, c) => advance(reel, seconds, now, live.current.columns[c]!));
      paint();
      if (reels.every(settled)) rest();
      if (reels.some((reel) => reel.mode !== 'idle')) {
        frame.current = requestAnimationFrame(tick);
        return;
      }
      frame.current = 0;
      last.current = 0;
    },
    [paint, reels, rest],
  );

  const start = useCallback((): void => {
    if (frame.current === 0) frame.current = requestAnimationFrame(tick);
  }, [tick]);

  const spin = useCallback(
    (c: number, target: number, k?: number): void => {
      const reel = reels[c];
      if (reel === undefined) return;
      if (!live.current.still) {
        springTo(reel, target, k);
        start();
        return;
      }
      land(reel, target);
      paint();
      if (frame.current === 0) rest();
    },
    [paint, reels, rest, start],
  );

  useImperativeHandle(
    ref,
    () => ({
      land() {
        const moved = turned.current;
        turned.current = false;
        drag.current = null;
        reels.forEach((reel, c) => {
          land(reel, snap(reel.mode === 'drag' ? reel.at : reel.target, live.current.columns[c]!));
        });
        paint();
        return { entries: entries(), turned: moved };
      },
    }),
    [entries, paint, reels],
  );

  useLayoutEffect(() => {
    paint();
    return () => {
      cancelAnimationFrame(frame.current);
      frame.current = 0;
      clearTimeout(wheelTimer.current);
    };
  }, [paint]);

  const key = value.join();
  useEffect(() => {
    // A person's own move wins: it is reported when the reels stand still.
    if (turned.current) return;
    key.split(',').forEach((entry, c) => {
      const reel = reels[c];
      const column = live.current.columns[c];
      if (reel === undefined || column === undefined) return;
      const from = Math.round(reel.target);
      const to = rowOf(Number(entry), from, column);
      if (to !== from) spin(c, to);
    });
  }, [key, rests, reels, spin]);

  // React's own wheel listener is passive: it cannot hold the page still.
  useEffect(() => {
    const stops = nodes.current.map((node, c) => {
      if (node === null) return () => undefined;
      const onWheel = (event: WheelEvent): void => {
        if (event.ctrlKey || Math.abs(event.deltaY) < Math.abs(event.deltaX)) return;
        event.preventDefault();
        const reel = reels[c];
        const column = live.current.columns[c];
        if (reel === undefined || column === undefined || reel.mode === 'drag') return;
        const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 240 : 1;
        const from = reel.mode === 'wheel' ? reel.target : reel.at;
        const to = from + (event.deltaY * unit) / (rowHeight(node) * 1.4);
        turned.current = true;
        reel.mode = 'wheel';
        reel.wheelAt = performance.now();
        reel.target = column.loop ? to : clamp(to, -0.35, column.count - 0.65);
        if (!live.current.still) {
          start();
          return;
        }
        reel.at = reel.target;
        paint();
        clearTimeout(wheelTimer.current);
        wheelTimer.current = window.setTimeout(() => {
          reels.forEach((one, at) => {
            if (one.mode === 'wheel') land(one, snap(one.at, live.current.columns[at]!));
          });
          paint();
          rest();
        }, WHEEL_REST);
      };
      node.addEventListener('wheel', onWheel, { passive: false });
      return () => node.removeEventListener('wheel', onWheel);
    });
    return () => stops.forEach((stop) => stop());
  }, [paint, reels, rest, start]);

  const onPointerDown = (event: PointerEvent<HTMLDivElement>, c: number): void => {
    const reel = reels[c];
    if (event.button !== 0 || drag.current !== null || reel === undefined) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    event.currentTarget.focus({ preventScroll: true });
    // A press that stops a reel on its way leaves it on another row than its value.
    if (reel.mode !== 'idle') turned.current = true;
    reel.mode = 'drag';
    reel.speed = 0;
    reel.samples = [{ time: performance.now(), at: reel.at }];
    drag.current = {
      column: c,
      pointer: event.pointerId,
      y: event.clientY,
      at: reel.at,
      row: rowHeight(event.currentTarget),
      moved: false,
    };
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    const grip = drag.current;
    if (grip === null || grip.pointer !== event.pointerId) return;
    const reel = reels[grip.column]!;
    const way = event.clientY - grip.y;
    if (Math.abs(way) > 3 && !grip.moved) {
      grip.moved = true;
      turned.current = true;
    }
    if (!grip.moved) return;
    reel.at = held(grip.at - way / grip.row, columns[grip.column]!);
    const now = performance.now();
    reel.samples.push({ time: now, at: reel.at });
    while (reel.samples.length > 2 && now - reel.samples[0]!.time > 100) reel.samples.shift();
    start();
  };

  const onPointerUp = (event: PointerEvent<HTMLDivElement>): void => {
    const grip = drag.current;
    if (grip === null || grip.pointer !== event.pointerId) return;
    drag.current = null;
    const c = grip.column;
    const reel = reels[c]!;
    const column = columns[c]!;
    if (!grip.moved) {
      const box = event.currentTarget.getBoundingClientRect();
      const way = clamp((event.clientY - (box.top + box.height / 2)) / (RADIUS * grip.row), -0.98, 0.98);
      const to = snap(Math.round(reel.at) + Math.round(Math.asin(way) / TURN), column);
      if (to !== Math.round(grip.at)) turned.current = true;
      spin(c, to);
      return;
    }
    const speed = speedOf(reel, performance.now());
    if (still) {
      spin(c, snap(reel.at, column));
      return;
    }
    release(reel, speed, column);
    start();
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>, c: number): void => {
    const reel = reels[c];
    const column = columns[c];
    if (reel === undefined || column === undefined || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === 'Enter') {
      event.preventDefault();
      onEnter?.();
      return;
    }
    if (event.key === ' ') {
      event.preventDefault();
      return;
    }
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      nodes.current[c + (event.key === 'ArrowLeft' ? -1 : 1)]?.focus();
      return;
    }
    const from = Math.round(reel.mode === 'idle' || reel.mode === 'spring' ? reel.target : reel.at);
    const first = column.loop ? from - mod(from, column.count) : 0;
    const moves: Readonly<Record<string, number>> = {
      ArrowUp: from - 1,
      ArrowDown: from + 1,
      PageUp: from - column.page,
      PageDown: from + column.page,
      Home: first,
      End: first + column.count - 1,
    };
    const to = moves[event.key] ?? typedRow(event.key, from, column);
    if (to === null) return;
    event.preventDefault();
    const row = snap(to, column);
    if (row === from) return;
    turned.current = true;
    spin(c, row, motionX.reel.key);
  };

  /** The row the typed keys name, or null. The keys of one value come within `TYPING`. */
  const typedRow = (pressed: string, from: number, column: ReelColumn): number | null => {
    if (pressed.length !== 1) return null;
    const find = (text: string): number | null => {
      // One key goes on from the row in the lens; the next ones may keep it.
      const skip = text.length > 1 ? 0 : 1;
      for (let i = 0; i < column.count; i += 1) {
        const entry = mod(from + skip + i, column.count);
        if (startsWithTyped(column.text(entry), text)) return rowOf(entry, from, column);
      }
      return null;
    };
    const now = performance.now();
    const letter = pressed.toLowerCase();
    const text = (now - typed.current.at < TYPING ? typed.current.text : '') + letter;
    const row = find(text);
    typed.current = { text: row === null ? letter : text, at: now };
    return row ?? find(letter);
  };

  return (
    <div className={styles.stage}>
      <span className={styles.lens} aria-hidden="true" />
      {columns.map((column, c) => {
        const entry = value[c] ?? 0;
        return (
          <div
            key={column.label}
            ref={(node) => {
              nodes.current[c] = node;
            }}
            className={styles.reel}
            data-align={column.align}
            role="spinbutton"
            tabIndex={0}
            aria-label={column.label}
            aria-valuemin={0}
            aria-valuemax={column.count - 1}
            aria-valuenow={entry}
            aria-valuetext={column.text(entry)}
            onPointerDown={(event) => onPointerDown(event, c)}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onKeyDown={(event) => onKeyDown(event, c)}
          >
            <span className={styles.focus} aria-hidden="true" />
            <Rows className={styles.drum} />
            <Rows className={styles.window} />
          </div>
        );
      })}
    </div>
  );
}

/** Measured, so a drag stays under the pointer while the panel is still growing. */
function rowHeight(node: HTMLElement): number {
  return node.lastElementChild?.getBoundingClientRect().height || 36;
}

/** Empty: `paint` writes the words, 60 times a second while a reel turns. */
function Rows({ className }: { className: string | undefined }): ReactElement {
  return (
    <span className={className} aria-hidden="true">
      {Array.from({ length: SLOTS }, (_, slot) => (
        <span key={slot} className={styles.row} />
      ))}
    </span>
  );
}
