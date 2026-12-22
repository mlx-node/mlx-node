// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import {
  CircleCheck,
  CircleDashed,
  CircleDot,
  CircleMinus,
  CircleSlash,
  CircleX,
  Sunrise,
  type LucideIcon,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useRef, useState, type KeyboardEvent, type ReactElement } from 'react';

import { dayWords } from '../../../lib/personal/moment-words';
import { motionTokens } from '../../arc/motion-tokens';
import { Tooltip } from '../../arc/tooltip/tooltip';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './agent-routines.module.css';
import type { RoutineResult, RoutineTick } from './routine-types';
import { pastText, ROUTINES } from './routine-words';

export const TICK_COUNT = 14;
const TICK = 4;
const GAP = 3;
const STEP = TICK + GAP;

/** One slot to the left when a new run arrives. */
const slide = { duration: motionTokens.duration.standard, ease: [...motionTokens.ease.standard] } as const;

export const RESULT_ICONS: Record<RoutineResult | 'live', LucideIcon> = {
  told: CircleCheck,
  brief: Sunrise,
  quiet: CircleMinus,
  failed: CircleX,
  cancelled: CircleSlash,
  missed: CircleDashed,
  live: CircleDot,
};

const ORDER: ReadonlyArray<RoutineResult> = ['told', 'brief', 'quiet', 'failed', 'cancelled', 'missed'];

function wordOf(result: RoutineResult, unit: 'run' | 'day'): string {
  return result === 'quiet' && unit === 'day' ? ROUTINES.noChange : ROUTINES.results[result];
}

function summaryOf(title: string, shown: readonly RoutineTick[], unit: 'run' | 'day'): string {
  const parts = ORDER.map((result) => [result, shown.filter((tick) => tick.result === result).length] as const)
    .filter(([, count]) => count > 0)
    .map(([result, count]) => `${count} ${wordOf(result, unit).toLowerCase()}`);
  const live = shown.filter((tick) => tick.result === null).length;
  if (live > 0) parts.push(`${live} ${ROUTINES.live.toLowerCase()}`);
  return ROUTINES.ticks(title, shown.length, unit === 'day' ? 'day' : 'time', parts.join(', '));
}

export interface RunTicksProps {
  title: string;
  ticks: readonly RoutineTick[];
  now: number;
  /** What one tick stands for. */
  unit: 'run' | 'day';
  /** The reason of a run, when it is known: the last line of its tooltip. */
  whyOf?: (id: string) => string;
}

/**
 * The last 14 runs, or days of a monitor, as thin bars, newest on the right. Each has a fixed slot, so a new run slides in from the right while the
 * others move one slot on. One tab stop: the arrows, Home and End go from run to run and show its tooltip. Shape says what
 * colour says: a failed run is a broken bar, a run that never happened an empty one.
 */
export function RunTicks({ title, ticks, now, unit, whyOf }: RunTicksProps): ReactElement | null {
  const still = useStaticMotion();
  const box = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState<string | null>(null);
  const shown = ticks.slice(-TICK_COUNT);
  const offset = TICK_COUNT - shown.length;
  const at = shown.findIndex((tick) => tick.id === active);
  const stop = at === -1 ? shown.length - 1 : at;

  const onKeyDown = (event: KeyboardEvent): void => {
    const last = shown.length - 1;
    let next: number;
    if (event.key === 'ArrowRight') next = Math.min(last, stop + 1);
    else if (event.key === 'ArrowLeft') next = Math.max(0, stop - 1);
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = last;
    else return;
    event.preventDefault();
    const target = shown[next];
    if (target === undefined) return;
    setActive(target.id);
    box.current?.querySelector<HTMLElement>(`[data-run="${CSS.escape(target.id)}"]`)?.focus();
  };

  if (shown.length === 0) return null;
  return (
    <div
      ref={box}
      className={styles.ticks}
      role="group"
      aria-label={summaryOf(title, shown, unit)}
      style={{ width: TICK_COUNT * STEP - GAP }}
    >
      {Array.from({ length: offset }, (_, index) => (
        <span
          key={`empty-${index}`}
          className={styles.tickSlot}
          style={{ transform: `translateX(${index * STEP}px)` }}
          aria-hidden="true"
        >
          <span className={styles.tick} data-result="empty" />
        </span>
      ))}
      <AnimatePresence initial={false}>
        {shown.map((tick, index) => {
          const slot = offset + index;
          const key = tick.result ?? 'live';
          const Icon = RESULT_ICONS[key];
          const word = tick.result === null ? ROUTINES.live : wordOf(tick.result, unit);
          const time = unit === 'day' ? dayWords(tick.at, now) : pastText(tick.at, now);
          const why = whyOf?.(tick.id) ?? '';
          return (
            <motion.span
              key={tick.id}
              className={styles.tickSlot}
              initial={{ x: (still ? slot : slot + 1) * STEP, opacity: 0 }}
              animate={{ x: slot * STEP, opacity: 1 }}
              exit={{ x: (still ? slot : slot - 1) * STEP, opacity: 0 }}
              transition={still ? { duration: 0 } : slide}
            >
              <Tooltip
                content={
                  <span className={styles.runTip}>
                    <span className={styles.runTipHead} data-result={key}>
                      <Icon size={14} strokeWidth={1.75} aria-hidden="true" />
                      {word}
                      <span className={styles.runTipTime}>{time}</span>
                    </span>
                    {why !== '' ? <span className={styles.runTipText}>{why}</span> : null}
                  </span>
                }
              >
                <span
                  role="img"
                  className={styles.tick}
                  data-result={key}
                  data-run={tick.id}
                  tabIndex={index === stop ? 0 : -1}
                  aria-label={why === '' ? `${word}, ${time}` : `${word}, ${time}: ${why}`}
                  onKeyDown={onKeyDown}
                  onFocus={() => setActive(tick.id)}
                />
              </Tooltip>
            </motion.span>
          );
        })}
      </AnimatePresence>
    </div>
  );
}
