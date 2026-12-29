// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import {
  ArrowRight,
  ChevronDown,
  Ellipsis,
  Folder,
  Globe,
  Mail,
  MessageCircle,
  NotebookText,
  Pause,
  Pencil,
  Play,
  Power,
  RotateCcw,
  Rss,
  ScrollText,
  Search,
  Square,
  Sunrise,
  Trash2,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import {
  forwardRef,
  useId,
  useState,
  type KeyboardEvent,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { cn } from '../../../lib/cn';
import { formatClock } from '../../../lib/format';
import { pathParts, tildePath } from '../../../lib/paths';
import { momentWords } from '../../../lib/personal/moment-words';
import { hostLabel } from '../../../lib/web-address';
import { Badge } from '../../arc/badge/badge';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { Switch } from '../../arc/switch/switch';
import { Tooltip } from '../../arc/tooltip/tooltip';
import { GithubMark } from '../brand-mark/brand-mark';
import { IconButton } from '../icon-button/icon-button';
import { LiveLabel } from '../live-label/live-label';
import { Menu, MenuItem, MenuList, MenuSeparator, MenuSub } from '../menu/menu';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './agent-routines.module.css';
import { Collapse, cutTitle, Fade } from './routine-parts';
import { RESULT_ICONS, RunTicks } from './routine-ticks';
import type {
  RoutineItem,
  RoutinePauseUntil,
  RoutinePlace,
  RoutineReads,
  RoutineResult,
  RoutineRun,
  RoutineTarget,
} from './routine-types';
import { capital, dayStart, nextText, pastText, placeOf, ROUTINES, targetText } from './routine-words';

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
/** A look takes a moment, and the page reads its end within a minute: until then the next one comes "in 1 min". */
const LOOK_ENDS = 2 * MINUTE;
/** From this hour on "this evening" is over: the host would make it two hours. */
const EVENING_ENDS = 18;

export type RowMove = -1 | 1 | 'first' | 'last';

/** Everything of Personal waits, reminders and tasks do not. `until` null: until the user resumes. */
export interface RoutinesPause {
  until: number | null;
}

const TARGET_ICONS: Record<RoutineTarget['type'], LucideIcon> = {
  page: Globe,
  search: Search,
  feed: Rss,
  folder: Folder,
};

const READ_MARK = { size: 14, strokeWidth: 1.75 } as const;
const READ_ICONS: Record<RoutineReads, ReactNode> = {
  web: <Globe {...READ_MARK} />,
  private: <NotebookText {...READ_MARK} />,
  mail: <Mail {...READ_MARK} />,
  messages: <MessageCircle {...READ_MARK} />,
  github: <GithubMark size={14} />,
  nothing: null,
};

const GOES_ICONS: Record<RoutinePlace, LucideIcon> = {
  message: MessageCircle,
  brief: Sunrise,
  log: ScrollText,
  silent: MessageCircle,
};

function targetShort(target: RoutineTarget): string {
  if (target.type === 'search') return target.query;
  if (target.type === 'folder') return pathParts(target.path).at(-1) ?? target.path;
  return hostLabel(target.url);
}

interface Status {
  key: string;
  text: string;
  tone?: 'fault' | 'wait' | 'live';
}

function pausedText(until: number | null, now: number): string {
  if (until === null) return ROUTINES.paused;
  return ROUTINES.pausedUntil(dayStart(until) === dayStart(now) ? formatClock(until) : momentWords(until, now));
}

/** One line for where it stands: it runs, why it waits, what went wrong, or when it comes next. */
function statusOf(item: RoutineItem, now: number, pause: RoutinesPause | null): Status | null {
  const { live } = item;
  if (live?.state === 'running') return { key: 'live', text: ROUTINES.running, tone: 'live' };
  if (item.waiting !== null) return { key: item.waiting, text: ROUTINES.waits[item.waiting], tone: 'wait' };
  if (live !== null) return { key: 'turn', text: ROUTINES.waitsTurn, tone: 'wait' };
  if (item.state === 'draft') return { key: 'draft', text: ROUTINES.draft, tone: 'wait' };
  if (item.state === 'ended') return { key: 'ended', text: item.neverOn === true ? ROUTINES.notOn : ROUTINES.ended };
  if (item.problem !== null) return { key: 'fault', text: item.problem, tone: 'fault' };
  if (item.state === 'paused') return { key: 'paused', text: pausedText(item.pausedUntil, now) };
  const isHeld = pause !== null && item.kind !== 'reminder' && item.kind !== 'task';
  if (isHeld) return { key: 'pause', text: pausedText(pause.until, now) };
  if (item.nextAt === null) return null;
  const isLooking = item.kind === 'monitor' && item.nextAt <= now && now - item.nextAt < LOOK_ENDS;
  if (isLooking) return { key: 'next', text: nextText(now + MINUTE, now) };
  if (item.nextAt <= now) return { key: 'due', text: capital(nextText(item.nextAt, now)) };
  if (item.plan.type !== 'once') return { key: 'next', text: nextText(item.nextAt, now) };
  // The plan of a one-time job already says its time.
  return item.nextAt - now < HOUR ? { key: 'soon', text: capital(nextText(item.nextAt, now)) } : null;
}

function lastText(last: RoutineRun, result: RoutineResult, now: number): string {
  const time = pastText(last.startedAt ?? last.createdAt, now);
  return result === 'missed' ? ROUTINES.missedRun(time) : ROUTINES.lastRun(time);
}

/** Run now and Stop share one button and one width: both labels sit in the same cell and crossfade. */
function RunLabel({ running }: { running: boolean }): ReactElement {
  const still = useStaticMotion();
  const fade = { duration: still ? 0 : motionTokens.duration.fast, ease: [...motionTokens.ease.standard] } as const;
  return (
    <span className={styles.runStack}>
      <motion.span className={styles.runLayer} initial={false} animate={{ opacity: running ? 0 : 1 }} transition={fade}>
        <Play size={14} strokeWidth={1.75} className={styles.playIcon} aria-hidden="true" />
        <span className={styles.runLabel}>{ROUTINES.run}</span>
      </motion.span>
      <motion.span className={styles.runLayer} initial={false} animate={{ opacity: running ? 1 : 0 }} transition={fade}>
        <Square size={12} strokeWidth={2} aria-hidden="true" />
        <span className={styles.runLabel}>{ROUTINES.stop}</span>
      </motion.span>
    </span>
  );
}

/** What it looks at and where a result goes, as small marks. A screen reader gets one sentence. */
function Marks(props: { item: RoutineItem; home: string | null; isBriefOff: boolean }): ReactElement {
  const { item, home } = props;
  const { target } = item;
  const place = placeOf(item, props.isBriefOff);
  const GoesIcon = GOES_ICONS[place];
  const full = target === null ? null : target.type === 'folder' ? tildePath(target.path, home) : targetText(target);
  const said = [
    full === null ? ROUTINES.readsLine[item.reads] : ROUTINES.watches(full),
    ROUTINES.goesLine[place],
  ].filter((part) => part !== '');
  const TargetIcon = target === null ? null : TARGET_ICONS[target.type];
  return (
    <div className={styles.meta}>
      <span className={styles.srOnly}>{`${said.join('. ')}.`}</span>
      {target !== null && TargetIcon !== null && full !== null ? (
        <Tooltip content={full}>
          <span className={styles.target} aria-hidden="true">
            <TargetIcon size={14} strokeWidth={1.75} />
            <span className={styles.targetText}>{targetShort(target)}</span>
          </span>
        </Tooltip>
      ) : item.reads !== 'nothing' ? (
        <Tooltip content={ROUTINES.readsLine[item.reads]}>
          <span className={styles.mark} aria-hidden="true">
            {READ_ICONS[item.reads]}
          </span>
        </Tooltip>
      ) : null}
      {target !== null || item.reads !== 'nothing' ? (
        <ArrowRight size={12} strokeWidth={1.75} className={styles.metaArrow} aria-hidden="true" />
      ) : null}
      <Tooltip content={ROUTINES.goesLine[place]}>
        <span className={styles.goes} aria-hidden="true">
          <GoesIcon size={14} strokeWidth={1.75} />
          <span className={styles.goesText}>{ROUTINES.goesShort[place]}</span>
        </span>
      </Tooltip>
    </div>
  );
}

function PauseItem(props: { until: RoutinePauseUntil; onPause: (until: RoutinePauseUntil) => void }): ReactElement {
  return <MenuItem label={ROUTINES.pauseChoice[props.until ?? 'open']} onSelect={() => props.onPause(props.until)} />;
}

export interface RoutineRowProps {
  item: RoutineItem;
  now: number;
  home: string | null;
  pause: RoutinesPause | null;
  isBriefOff: boolean;
  /** The step of the run in progress. */
  step: string | null;
  open: boolean;
  /** The open row's content: the details or the form. */
  body: ReactNode;
  whyOf: (id: string) => string;
  /** Says of what kind it is, in a card that mixes them. */
  isMixed?: boolean;
  onOpenChange: (open: boolean) => void;
  onMove: (move: RowMove) => void;
  onToggle: (on: boolean) => void;
  onRun?: () => void;
  onStop?: () => void;
  onPause?: (until: RoutinePauseUntil) => void;
  onEdit?: () => void;
  onDelete?: () => void;
}

/** What brings back one that ended. `set`: its one time has passed, so it needs a new one. A task has Run now. */
export function wayBack(item: Pick<RoutineItem, 'state' | 'kind' | 'plan'>): 'on' | 'set' | null {
  if (item.state !== 'ended' || item.kind === 'task') return null;
  return item.plan.type === 'once' ? 'set' : 'on';
}

/**
 * One job. Line one: the title and the switch, with Run now in a slot of its own that shows on hover or focus. Line two: the
 * plan in words and where it stands, with the last run on the right. Line three: what it looks at, where a result goes, and the
 * run history. A press anywhere on the head opens the row in place.
 */
export const RoutineRow = forwardRef<HTMLButtonElement, RoutineRowProps>(function RoutineRow(props, ref) {
  const { item, now, open, step } = props;
  const bodyId = useId();
  const [menu, setMenu] = useState(false);
  const status = statusOf(item, now, props.pause);
  const running = item.live !== null;
  const canRun = item.kind !== 'reminder' && item.state !== 'draft' && props.onRun !== undefined;
  const canStop = running && props.onStop !== undefined;
  const last = item.last;
  const lastResult = last === null ? null : (last.result ?? (last.state === 'done' ? 'quiet' : 'failed'));
  const LastIcon = lastResult === null ? null : RESULT_ICONS[lastResult];
  const isReminder = item.kind === 'reminder';
  const looked = item.kind === 'monitor' ? item.checkedAt : undefined;
  const looks = item.looksToday ?? 0;
  const back = wayBack(item);
  const { onPause } = props;
  const canPause = item.state === 'on' && onPause !== undefined;
  const ticks = (
    <RunTicks
      title={item.title}
      ticks={item.ticks}
      now={now}
      unit={item.kind === 'monitor' ? 'day' : 'run'}
      whyOf={props.whyOf}
    />
  );

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>): void => {
    const move: RowMove | null =
      event.key === 'ArrowDown'
        ? 1
        : event.key === 'ArrowUp'
          ? -1
          : event.key === 'Home'
            ? 'first'
            : event.key === 'End'
              ? 'last'
              : null;
    if (move === null) return;
    event.preventDefault();
    props.onMove(move);
  };

  // The title button has the semantics; the rest of the head only makes the target larger.
  const onHeadClick = (event: MouseEvent<HTMLDivElement>): void => {
    const target = event.target as Element;
    if (!event.currentTarget.contains(target) || target.closest('button, [data-row-control]') !== null) return;
    if ((window.getSelection()?.toString() ?? '') !== '') return;
    props.onOpenChange(!open);
  };

  return (
    <div
      className={styles.row}
      data-open={open ? '' : undefined}
      data-off={item.state === 'on' ? undefined : ''}
      data-running={item.live?.state === 'running' ? '' : undefined}
    >
      <div className={styles.head} onClick={onHeadClick}>
        <div className={styles.line}>
          <h3 className={styles.name}>
            <button
              ref={ref}
              type="button"
              className={styles.nameButton}
              aria-expanded={open}
              aria-controls={open ? bodyId : undefined}
              onClick={() => props.onOpenChange(!open)}
              onKeyDown={onKeyDown}
            >
              <span className={styles.nameText} onPointerEnter={cutTitle}>
                {item.title}
              </span>
              <ChevronDown size={14} strokeWidth={1.75} className={styles.chevron} aria-hidden="true" />
            </button>
          </h3>
          {item.proposal != null ? (
            <Badge size="sm" tone="info" className={styles.suggested}>
              {/* A narrow row has room for one word. */}
              <span className={styles.suggestedLong}>{ROUTINES.proposal}</span>
              <span className={styles.suggestedShort} aria-hidden="true">
                {ROUTINES.proposalShort}
              </span>
            </Badge>
          ) : null}
          <div className={styles.controls} data-row-control="">
            {canRun || canStop ? (
              <span className={styles.runSlot} data-stop={canStop ? '' : undefined}>
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  className={styles.runButton}
                  aria-label={canStop ? ROUTINES.stopName(item.title) : ROUTINES.runName(item.title)}
                  disabled={running && !canStop}
                  onClick={canStop ? props.onStop : props.onRun}
                >
                  <RunLabel running={canStop} />
                </Button>
              </span>
            ) : null}
            <Menu
              label={ROUTINES.more(item.title)}
              open={menu}
              onOpenChange={setMenu}
              side="bottom"
              align="end"
              trigger={
                <IconButton
                  label={ROUTINES.more(item.title)}
                  tooltip={false}
                  className={styles.moreButton}
                  icon={<Ellipsis size={16} strokeWidth={1.75} />}
                />
              }
            >
              {canStop ? (
                <MenuItem
                  icon={<Square size={14} strokeWidth={1.75} />}
                  label={ROUTINES.stop}
                  onSelect={props.onStop!}
                />
              ) : canRun ? (
                <MenuItem
                  icon={<Play size={14} strokeWidth={1.75} />}
                  label={ROUTINES.run}
                  disabled={running}
                  onSelect={props.onRun!}
                />
              ) : null}
              {canPause ? (
                <MenuSub
                  icon={<Pause size={14} strokeWidth={1.75} />}
                  label={ROUTINES.pause}
                  panelLabel={ROUTINES.pauseName(item.title)}
                >
                  <MenuList>
                    <PauseItem until="hour" onPause={onPause} />
                    {new Date(now).getHours() < EVENING_ENDS ? <PauseItem until="evening" onPause={onPause} /> : null}
                    <PauseItem until="tomorrow" onPause={onPause} />
                    <PauseItem until={null} onPause={onPause} />
                  </MenuList>
                </MenuSub>
              ) : null}
              {back === 'on' ? (
                <MenuItem
                  icon={
                    item.neverOn === true ? (
                      <Power size={14} strokeWidth={1.75} />
                    ) : (
                      <RotateCcw size={14} strokeWidth={1.75} />
                    )
                  }
                  label={item.neverOn === true ? ROUTINES.turnOn : ROUTINES.again}
                  onSelect={() => props.onToggle(true)}
                />
              ) : null}
              {props.onEdit !== undefined ? (
                <MenuItem
                  icon={
                    back === 'set' ? (
                      <RotateCcw size={14} strokeWidth={1.75} />
                    ) : (
                      <Pencil size={14} strokeWidth={1.75} />
                    )
                  }
                  label={back === 'set' ? ROUTINES.setAgain : ROUTINES.change}
                  onSelect={props.onEdit}
                />
              ) : null}
              {props.onDelete !== undefined ? (
                <>
                  <MenuSeparator />
                  <MenuItem
                    icon={<Trash2 size={14} strokeWidth={1.75} />}
                    label={ROUTINES.remove}
                    onSelect={props.onDelete}
                  />
                </>
              ) : null}
            </Menu>
            {item.state === 'ended' ? null : (
              <Switch
                className={styles.switch}
                checked={item.state === 'on'}
                onCheckedChange={props.onToggle}
                aria-label={item.title}
              />
            )}
          </div>
        </div>

        <div className={styles.line} data-ticks={isReminder && item.ticks.length > 0 ? '' : undefined}>
          <p className={styles.when} data-tone={status?.tone}>
            <span className={cn(styles.plan, styles.planPart)} onPointerEnter={cutTitle}>
              {props.isMixed === true ? `${ROUTINES.one[item.kind]} · ${item.when}` : item.when}
            </span>
            {status !== null ? (
              <>
                <span className={cn(styles.dot, styles.planPart)} aria-hidden="true">
                  ·
                </span>
                <span className={styles.statusSlot}>
                  <Fade swapKey={status.key} className={styles.status}>
                    {status.tone === 'live' ? (
                      <>
                        <LiveLabel active className={styles.live}>
                          {status.text}
                        </LiveLabel>
                        {step !== null && step !== '' ? (
                          <>
                            <span className={styles.dot} aria-hidden="true">
                              ·
                            </span>
                            <span className={styles.statusSlot}>
                              <Fade swapKey={step} className={styles.statusText}>
                                {step}
                              </Fade>
                            </span>
                          </>
                        ) : null}
                      </>
                    ) : (
                      <>
                        {status.tone === 'fault' ? (
                          <TriangleAlert size={14} strokeWidth={1.75} className={styles.faultIcon} aria-hidden="true" />
                        ) : null}
                        <span className={styles.statusText} data-tone={status.tone} onPointerEnter={cutTitle}>
                          {status.key === 'next' ? (
                            <span className={styles.nextWord}>{`${ROUTINES.next} `}</span>
                          ) : null}
                          {status.text}
                        </span>
                      </>
                    )}
                  </Fade>
                </span>
              </>
            ) : null}
          </p>
          {isReminder ? (
            <div className={styles.ticksSlot} data-row-control="">
              {ticks}
            </div>
          ) : (
            <p className={styles.last}>
              <Fade
                swapKey={looked === undefined ? (last?.id ?? 'none') : looked === null ? 'none' : 'looked'}
                className={styles.lastPhase}
              >
                {looked !== undefined ? (
                  <span>
                    {looked === null
                      ? ROUTINES.noLooks
                      : [
                          ROUTINES.lastLook(pastText(looked, now)),
                          ...(looks > 0 ? [ROUTINES.looksToday(looks)] : []),
                        ].join(' · ')}
                  </span>
                ) : last !== null && LastIcon !== null && lastResult !== null ? (
                  <>
                    <LastIcon
                      size={14}
                      strokeWidth={1.75}
                      className={styles.resultIcon}
                      data-result={lastResult}
                      aria-hidden="true"
                    />
                    {lastResult === 'missed' ? null : (
                      <span className={styles.srOnly}>{`${ROUTINES.results[lastResult]}. `}</span>
                    )}
                    <span>{lastText(last, lastResult, now)}</span>
                  </>
                ) : (
                  <span>{ROUTINES.noRuns}</span>
                )}
              </Fade>
            </p>
          )}
        </div>

        {isReminder ? null : (
          <div className={styles.line}>
            <Marks item={item} home={props.home} isBriefOff={props.isBriefOff} />
            <div className={styles.ticksSlot} data-row-control="">
              {ticks}
            </div>
          </div>
        )}

        <AnimatePresence initial={false}>
          {item.live?.state === 'running' ? (
            <motion.span
              key="progress"
              className={styles.progress}
              aria-hidden="true"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: motionTokens.duration.standard }}
            >
              <span className={styles.progressFill} />
            </motion.span>
          ) : null}
        </AnimatePresence>
      </div>

      <Collapse open={open} id={bodyId}>
        {props.body}
      </Collapse>
    </div>
  );
});
