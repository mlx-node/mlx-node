// Adapted from the Arc item calendar (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { ChevronDown, ChevronLeft, ChevronRight } from 'lucide-react';
import {
  animate,
  AnimatePresence,
  motion,
  useIsPresent,
  useMotionValue,
  useTransform,
  type Transition,
} from 'motion/react';
import {
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import { reveal } from '../picker-field/reveal';
import { Reels, type ReelColumn, type ReelsHandle } from '../reels/reels';
import {
  addDays,
  addMonths,
  clampDay,
  clampMonth,
  dayNumber,
  dayText,
  inLimits,
  MONTH_NAMES,
  monthGrid,
  sayDay,
  shiftMonths,
  showMonth,
  WEEKDAY_NAMES,
  weekdayOf,
  yearRange,
  type Day,
  type DayLimits,
  type Month,
} from './calendar-day';
import styles from './date-field.module.css';
import { useToday } from './use-today';

export interface MonthPanelProps extends DayLimits {
  value: Day | null;
  onPick: (day: Day) => void;
}

const { spring, duration, ease } = motionTokens;
const STILL: Transition = { duration: duration.instant };
const JUMP: Transition = { duration: 0 };

const sameMonth = (a: Month, b: Month): boolean => a.year === b.year && a.month === b.month;
const monthOf = ({ year, month }: Month): Month => ({ year, month });

/** Where a day stands in the six weeks of a month, or -1. */
function cellOf(day: Day | null, month: Month): number {
  if (day === null) return -1;
  const first: Day = { ...month, day: 1 };
  const cell = dayNumber(day) - dayNumber(first) + weekdayOf(first);
  return cell >= 0 && cell < 42 ? cell : -1;
}

/**
 * The disk under the picked day. It is placed by week and weekday, not measured, so it goes in a straight line between
 * two days, also when a new pick meets it on its way.
 */
function PickedDisk({ cell }: { cell: number }): ReactElement {
  const still = useStaticMotion();
  const visible = cell >= 0;
  const column = useMotionValue(visible ? cell % 7 : 0);
  const row = useMotionValue(visible ? Math.floor(cell / 7) : 0);
  const opacity = useMotionValue(visible ? 1 : 0);
  const scale = useMotionValue(visible ? 1 : 0.7);
  // A percentage is of the disk, which is as large as a cell; the cells are 4 px apart.
  const transform = useTransform(
    () =>
      `translate(calc(${column.get()} * (100% + 4px)), calc(${row.get()} * (100% + 4px))) scale(${still ? 1 : scale.get()})`,
  );
  const hidden = useRef(!visible);
  useLayoutEffect(() => {
    if (!visible) {
      hidden.current = true;
      const fade: Transition = still ? STILL : { duration: duration.fast, ease: [...ease.standard] };
      const out = [animate(opacity, 0, fade), animate(scale, 0.7, fade)];
      return () => out.forEach((one) => one.stop());
    }
    const way = hidden.current || still ? JUMP : spring.morph;
    hidden.current = false;
    const move = [
      animate(column, cell % 7, way),
      animate(row, Math.floor(cell / 7), way),
      animate(opacity, 1, still ? STILL : { duration: duration.fast, ease: [...ease.enter] }),
      animate(scale, 1, still ? JUMP : spring.snappy),
    ];
    return () => move.forEach((one) => one.stop());
  }, [cell, visible, still, column, row, opacity, scale]);
  return (
    <motion.span className={styles.disk} style={{ transform, opacity }} aria-hidden="true">
      <span className={styles.diskFill} />
    </motion.span>
  );
}

/** Only the month that comes in takes the pointer and the keys. */
function MonthPane({ children }: { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const present = useIsPresent();
  return (
    <motion.div
      className={styles.pane}
      data-present={present ? '' : undefined}
      aria-hidden={present ? undefined : true}
      inert={!present}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={still ? STILL : spring.snappy}
    >
      {children}
    </motion.div>
  );
}

/** The reels over the days. On their way out neither Tab nor a click reaches them. */
function ReelsPane({ children }: { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.div
      className={styles.reels}
      inert={!useIsPresent()}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={still ? STILL : spring.snappy}
    >
      {children}
    </motion.div>
  );
}

/** One month of days; its title puts two reels in the place of the days, to go far. */
export function MonthPanel({ value, min, max, onPick }: MonthPanelProps): ReactElement {
  const still = useStaticMotion();
  const titleId = useId();
  const today = useToday();
  const limits = useMemo<DayLimits>(() => ({ min, max }), [min, max]);
  const [month, setMonth] = useState<Month>(() => monthOf(value ?? clampDay(today, limits)));
  const weeks = useMemo(() => monthGrid(month), [month]);
  /** The years of the reels while they show; the days show when it is null. */
  const [years, setYears] = useState<{ first: number; last: number } | null>(null);
  const [focused, setFocused] = useState<Day | null>(value);
  const body = useRef<HTMLDivElement>(null);
  const focusNext = useRef(false);
  const reels = useRef<ReelsHandle>(null);

  const valueKey = value === null ? '' : dayText(value);
  /** The pick of this panel; a value from the logic of the view brings its month. */
  const [own, setOwn] = useState(valueKey);
  const [glide, setGlide] = useState({ key: valueKey, day: value, from: '', length: 0 });
  if (glide.key !== valueKey) {
    const days = glide.day !== null && value !== null ? dayNumber(value) - dayNumber(glide.day) : 0;
    const columns = glide.day !== null && value !== null ? weekdayOf(value) - weekdayOf(glide.day) : 0;
    setGlide({ key: valueKey, day: value, from: glide.key, length: Math.hypot(columns, (days - columns) / 7) });
    if (value !== null && valueKey !== own) {
      setMonth(monthOf(value));
      setFocused(value);
    }
  }
  /** A number changes its color as the disk goes over it: late on the day it lands on, soon on the one it leaves. */
  const numberDelay = (key: string): CSSProperties | undefined => {
    if (still || glide.length === 0 || (key !== glide.key && key !== glide.from)) return undefined;
    const delay =
      key === glide.key ? Math.min(260, 95 + 85 * Math.log(glide.length)) : Math.max(20, 130 / glide.length);
    return { '--number-delay': `${Math.round(delay)}ms` } as CSSProperties;
  };

  const go = (by: number): void => setMonth((now) => clampMonth(addMonths(now, by), limits));
  const atFirst = sameMonth(clampMonth(addMonths(month, -1), limits), month);
  const atLast = sameMonth(clampMonth(addMonths(month, 1), limits), month);

  const pick = (day: Day): void => {
    setOwn(dayText(day));
    setFocused(day);
    onPick(day);
  };

  /** The one day Tab reaches: the last one with the focus, the picked one, today, else the first of the month. */
  const stop = [focused, value, today, ...weeks.flat()].find(
    (day) => day !== null && sameMonth(day, month) && inLimits(day, limits),
  );
  const stopKey = stop === undefined || stop === null ? '' : dayText(stop);

  useLayoutEffect(() => {
    if (!focusNext.current) return;
    const button = body.current?.querySelector<HTMLElement>('[data-present] [data-day][tabindex="0"]');
    if (button === null || button === undefined) return;
    focusNext.current = false;
    button.focus({ preventScroll: true });
    const panel = button.closest<HTMLElement>('[role="dialog"]');
    if (panel !== null) reveal(panel, button);
  });

  const onDayKeyDown = (event: KeyboardEvent, day: Day): void => {
    const weekday = weekdayOf(day);
    const by = event.shiftKey ? 12 : 1;
    const moves: Readonly<Record<string, () => Day>> = {
      ArrowLeft: () => addDays(day, -1),
      ArrowRight: () => addDays(day, 1),
      ArrowUp: () => addDays(day, -7),
      ArrowDown: () => addDays(day, 7),
      Home: () => addDays(day, -weekday),
      End: () => addDays(day, 6 - weekday),
      PageUp: () => shiftMonths(day, -by),
      PageDown: () => shiftMonths(day, by),
    };
    const move = moves[event.key];
    if (move === undefined) return;
    event.preventDefault();
    const to = clampDay(move(), limits);
    setFocused(to);
    setMonth(monthOf(to));
    focusNext.current = true;
  };

  const columns = useMemo<readonly ReelColumn[]>(
    () =>
      years === null
        ? []
        : [
            {
              label: CHAT.genui.month,
              count: 12,
              loop: true,
              align: 'end',
              page: 3,
              text: (entry) => MONTH_NAMES[entry] ?? '',
            },
            {
              label: CHAT.genui.year,
              count: years.last - years.first + 1,
              loop: false,
              align: 'start',
              page: 10,
              text: (entry) => String(years.first + entry),
            },
          ],
    [years],
  );
  const monthAt = (entries: readonly number[], first: number): Month =>
    clampMonth({ year: first + (entries[1] ?? 0), month: (entries[0] ?? 0) + 1 }, limits);

  const showDays = (): void => {
    const stand = reels.current?.land();
    if (years !== null && stand?.turned === true) setMonth(monthAt(stand.entries, years.first));
    setYears(null);
  };
  const showReels = (): void => {
    setYears(yearRange(today, limits, value === null ? [month.year] : [month.year, value.year]));
  };

  const fade = still ? STILL : spring.snappy;
  const title = showMonth(month);
  return (
    <section aria-labelledby={titleId}>
      <div className={styles.head}>
        <motion.button
          type="button"
          className={styles.title}
          aria-expanded={years !== null}
          aria-label={`${title}, ${CHAT.genui.chooseMonth}`}
          whileTap={still ? undefined : { scale: 0.97 }}
          transition={spring.snappy}
          onClick={years === null ? showReels : showDays}
        >
          <span className={styles.titleWords}>
            <AnimatePresence initial={false} mode="popLayout">
              <motion.span
                key={title}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={fade}
              >
                {title}
              </motion.span>
            </AnimatePresence>
          </span>
          <motion.span
            className={styles.titleMark}
            aria-hidden="true"
            layout={still ? false : 'position'}
            initial={false}
            animate={{ rotate: years === null ? 0 : 180 }}
            transition={still ? JUMP : spring.snappy}
          >
            <ChevronDown size={14} strokeWidth={1.75} />
          </motion.span>
        </motion.button>
        <span id={titleId} className={styles.srOnly} aria-live="polite">
          {title}
        </span>
        <span className={styles.nav}>
          <Button
            size="sm"
            variant="ghost"
            type="button"
            className={styles.today}
            disabled={!inLimits(today, limits)}
            aria-label={`${CHAT.genui.today}, ${sayDay(today)}`}
            onClick={() => {
              setMonth(monthOf(today));
              pick(today);
            }}
          >
            {CHAT.genui.today}
          </Button>
          <Button
            size="sm"
            variant="ghost"
            type="button"
            className={styles.step}
            aria-label={CHAT.genui.previousMonth}
            aria-disabled={atFirst || undefined}
            onClick={() => go(-1)}
          >
            <ChevronLeft size={16} strokeWidth={1.75} aria-hidden="true" />
          </Button>
          <Button
            size="sm"
            variant="ghost"
            type="button"
            className={styles.step}
            aria-label={CHAT.genui.nextMonth}
            aria-disabled={atLast || undefined}
            onClick={() => go(1)}
          >
            <ChevronRight size={16} strokeWidth={1.75} aria-hidden="true" />
          </Button>
        </span>
      </div>
      <div className={styles.body} ref={body}>
        <motion.div
          className={styles.days}
          initial={false}
          animate={{ opacity: years === null ? 1 : 0 }}
          transition={fade}
          inert={years !== null}
        >
          <div className={styles.weekdays} aria-hidden="true">
            {WEEKDAY_NAMES.map((name) => (
              <span key={name}>{name.slice(0, 2)}</span>
            ))}
          </div>
          <div className={styles.months}>
            <AnimatePresence initial={false}>
              <MonthPane key={title}>
                <PickedDisk cell={cellOf(value, month)} />
                <div className={styles.grid} role="grid" aria-label={title}>
                  {weeks.map((week) => (
                    <div key={dayText(week[0]!)} className={styles.week} role="row">
                      {week.map((day) => {
                        const key = dayText(day);
                        return (
                          <button
                            key={key}
                            type="button"
                            role="gridcell"
                            className={styles.day}
                            data-day={key}
                            data-outside={sameMonth(day, month) ? undefined : ''}
                            data-picked={key === valueKey ? '' : undefined}
                            aria-label={sayDay(day)}
                            aria-selected={key === valueKey}
                            aria-current={dayNumber(day) === dayNumber(today) ? 'date' : undefined}
                            tabIndex={key === stopKey ? 0 : -1}
                            disabled={!inLimits(day, limits)}
                            style={numberDelay(key)}
                            onFocus={() => setFocused(day)}
                            onKeyDown={(event) => onDayKeyDown(event, day)}
                            onClick={() => pick(day)}
                          >
                            <span className={styles.number}>{day.day}</span>
                          </button>
                        );
                      })}
                    </div>
                  ))}
                </div>
              </MonthPane>
            </AnimatePresence>
          </div>
        </motion.div>
        <AnimatePresence initial={false}>
          {years === null ? null : (
            <ReelsPane key="reels">
              <Reels
                ref={reels}
                columns={columns}
                value={[month.month - 1, month.year - years.first]}
                onRest={(entries) => setMonth(monthAt(entries, years.first))}
                onEnter={() => {
                  focusNext.current = true;
                  showDays();
                }}
              />
            </ReelsPane>
          )}
        </AnimatePresence>
      </div>
    </section>
  );
}
