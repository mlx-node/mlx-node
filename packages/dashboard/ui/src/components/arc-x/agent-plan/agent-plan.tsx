// Adapted from the Arc Pro component agent-plan (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { BellRing, BookOpen, CalendarClock, CircleAlert, CircleStop, Eye, type LucideIcon } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent } from 'motion/react';
import { useId, useLayoutEffect, useRef, useState, type ReactElement, type ReactNode, type Ref } from 'react';

import { momentWords } from '../../../lib/personal/moment-words';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { ROUTINES } from '../agent-routines/routine-words';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './agent-plan.module.css';
import { AutoHeight } from './auto-height';

/**
 * waiting: the user has not answered. on: it was turned on. done: it did its work and is over. discarded: the user said
 * not now, or it ended before that. replaced: a newer proposal took its place.
 */
export type AgentPlanState = 'waiting' | 'on' | 'done' | 'discarded' | 'replaced';
export type AgentPlanKind = 'routine' | 'monitor' | 'reminder' | 'task';
export type AgentPlanReads = 'web' | 'private' | 'mail' | 'messages' | 'github' | 'nothing';

export interface AgentPlanWords {
  kinds: Record<AgentPlanKind, string>;
  when: string;
  next: string;
  target: string;
  readsLabel: string;
  reads: Record<AgentPlanReads, string>;
  /** For `nothing` with a target. */
  readsTarget: string;
  tells: string;
  /** For an empty `tellWhen`. */
  tellsAlways: string;
  stops: string;
  /** For an empty `stopWhen`. */
  stopsNever: string;
  turnOn: string;
  change: string;
  notNow: string;
  open: string;
  on: string;
  /** The word before the next time of a plan that is on. */
  nextAt: string;
  done: string;
  discarded: string;
  undo: string;
  replaced: string;
  showPlan: string;
  hidePlan: string;
  /** Before each old value of a change. */
  was: string;
}

export const AGENT_PLAN_WORDS: AgentPlanWords = {
  kinds: ROUTINES.one,
  when: 'When',
  next: 'Next times',
  target: 'Looks at',
  readsLabel: 'Reads',
  // The same words as in the details of a routine.
  reads: ROUTINES.reads,
  readsTarget: ROUTINES.readsTarget,
  tells: 'Tells you',
  tellsAlways: 'Each time',
  stops: 'Stops',
  stopsNever: 'When you turn it off',
  turnOn: 'Turn on',
  change: 'Change',
  notNow: 'Not now',
  open: 'Open',
  on: 'On',
  nextAt: 'Next:',
  done: 'Done',
  discarded: 'Not turned on',
  undo: 'Undo',
  replaced: 'Replaced by a newer plan',
  showPlan: 'Show plan',
  hidePlan: 'Hide plan',
  was: 'Now:',
};

/** What a plan that is on says now, for a change of it. Only a value that differs is drawn, under the new one. */
export interface AgentPlanWas {
  title: string;
  task: string;
  when: string;
  target?: string | null;
  reads: AgentPlanReads;
  tellWhen: string;
  stopWhen: string;
}

export interface AgentPlanProps {
  kind: AgentPlanKind;
  title: string;
  /** The whole text the agent will work from. Empty: a plain reminder. */
  task: string;
  /** The plan in words: "Weekdays at 08:00". */
  when: string;
  /** The next times, epoch ms, soonest first. Three are shown. */
  next: readonly number[];
  /** What a monitor looks at: an address, a search, a folder. */
  target?: string | null;
  reads: AgentPlanReads;
  /** What follows "it tells you": "when there is a new article". Empty: each time. */
  tellWhen: string;
  /** What follows "it stops": "when the talk is over". Empty: until the user stops it. */
  stopWhen: string;
  /** A full sentence when the plan cannot work. Turn on is off while it stands. */
  problem?: string | null;
  /** What to know before the answer. */
  note?: string | null;
  /** For a change of a plan that is on. */
  was?: AgentPlanWas;
  /** Writes a time. Default: the day and the clock of this computer. */
  timeText?: (at: number) => string;
  state: AgentPlanState;
  /** The answer that is on its way. */
  busy?: 'turn-on' | 'not-now' | null;
  /** A full sentence when the last answer did not arrive. */
  error?: string | null;
  onTurnOn: () => void;
  /** Without it the plan can only be taken as it is. */
  onChange?: () => void;
  onNotNow: () => void;
  /** Where the plan lives once it is on. */
  onOpen?: () => void;
  /** Takes back "Not now". */
  onUndo?: () => void;
  words?: Partial<AgentPlanWords>;
}

const TIMES = 3;
/** px that pull the task up to 2px under the title, out of the head's bottom padding. */
const TASK_PULL = -12;

/** The agent writes a condition as the end of a sentence; here it stands alone. */
const capital = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

/** One shape for each state, so it never rests on the color alone. The check draws itself when a plan is turned on. */
function StatusGlyph({ state }: { state: AgentPlanState }): ReactElement {
  const still = useStaticMotion();
  if (state === 'on' || state === 'done')
    return (
      <svg viewBox="0 0 16 16" aria-hidden="true">
        {state === 'on' ? <circle cx="8" cy="8" r="7" className={styles.doneDisc} /> : null}
        <motion.path
          d={state === 'on' ? 'M5 8.25 7.1 10.3 11 6' : 'M3.5 8.5 6.5 11.5 12.5 4.75'}
          className={state === 'on' ? styles.ink : styles.quietCheck}
          initial={{ pathLength: still ? 1 : 0, pathSpacing: 1 }}
          animate={{ pathLength: 1, pathSpacing: 1 }}
          transition={
            still
              ? { duration: 0 }
              : { duration: motionTokens.duration.standard, ease: [...motionTokens.ease.enter], delay: 0.04 }
          }
        />
      </svg>
    );
  if (state === 'waiting')
    return (
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <circle cx="8" cy="8" r="6.25" className={styles.ring} />
      </svg>
    );
  return (
    <svg viewBox="0 0 16 16" aria-hidden="true">
      <circle cx="8" cy="8" r="6.25" className={styles.skipRing} />
      <path d={state === 'replaced' ? 'M5.4 8h5M8.6 6.1 10.5 8 8.6 9.9' : 'M5.6 8h4.8'} className={styles.skipDash} />
    </svg>
  );
}

/** The footer of one state. Old and new crossfade in place; the leaving one is out of reach at once. */
function Phase({
  ref,
  phase,
  children,
}: {
  ref?: Ref<HTMLDivElement>;
  phase: AgentPlanState;
  children: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  const present = useIsPresent();
  return (
    <motion.div
      ref={ref}
      className={styles.phase}
      data-phase={phase}
      aria-hidden={present ? undefined : true}
      inert={!present}
      initial={still ? { opacity: 0 } : { opacity: 0, y: 3 }}
      animate={{ opacity: 1, y: 0, transition: still ? { duration: 0 } : motionX.swap.in }}
      exit={{ opacity: 0, transition: still ? { duration: 0 } : motionX.swap.out }}
    >
      {children}
    </motion.div>
  );
}

function Was({ label, text }: { label: string; text: string }): ReactElement {
  return (
    <p className={styles.was}>
      <span className={styles.wasLabel}>{label}</span> {text}
    </p>
  );
}

function Fact({
  icon: Icon,
  label,
  was,
  children,
}: {
  icon: LucideIcon;
  label: string;
  /** The old value, when it differs. */
  was: ReactNode;
  children: ReactNode;
}): ReactElement {
  return (
    <div className={styles.row}>
      <dt className={styles.label}>
        <span className={styles.lead}>
          <Icon size={14} strokeWidth={1.75} aria-hidden="true" />
        </span>
        {label}
      </dt>
      <dd className={styles.value}>
        {children}
        {was}
      </dd>
    </div>
  );
}

const clockText = (at: number): string => momentWords(at, Date.now());

/**
 * A routine or a monitor the agent made and the user has not turned on: the whole plan, then the answer. The footer
 * follows the state, and a plan that was put away folds to its head.
 */
export function AgentPlan({
  kind,
  title,
  task,
  when,
  next,
  target,
  reads,
  tellWhen,
  stopWhen,
  problem = null,
  note = null,
  was,
  timeText = clockText,
  state,
  busy = null,
  error = null,
  onTurnOn,
  onChange,
  onNotNow,
  onOpen,
  onUndo,
  words: ownWords,
}: AgentPlanProps): ReactElement {
  const words = { ...AGENT_PLAN_WORDS, ...ownWords };
  const still = useStaticMotion();
  const id = useId();
  const titleId = `${id}-title`;
  const factsId = `${id}-facts`;
  const noticeId = `${id}-notice`;
  const noteId = `${id}-note`;
  const footRef = useRef<HTMLDivElement>(null);
  const putAway = state !== 'waiting' && state !== 'on';
  const [shownState, setShownState] = useState(state);
  const [open, setOpen] = useState(!putAway);
  const [said, setSaid] = useState('');

  const hasTarget = target !== undefined && target !== null && target !== '';
  const readsText = (from: AgentPlanReads, withTarget: boolean): string =>
    from === 'nothing' && withTarget ? words.readsTarget : words.reads[from];
  const tellsText = (from: string): string => (from === '' ? words.tellsAlways : capital(from));
  const stopsText = (from: string): string => (from === '' ? words.stopsNever : capital(from));
  /** Not under a plan that was answered: it is what counts now. */
  const old = state === 'waiting' ? was : undefined;
  const wasLine = (before: string | undefined, now: string): ReactNode =>
    before === undefined || before === now || before === '' ? null : <Was label={words.was} text={before} />;
  const oldTarget = old?.target ?? '';
  const first = next.length > 0 ? next[0]! : null;
  const statusText =
    state === 'on'
      ? first === null
        ? words.on
        : `${words.on}. ${words.nextAt} ${timeText(first)}`
      : state === 'replaced'
        ? words.replaced
        : words[state === 'done' ? 'done' : 'discarded'];

  if (shownState !== state) {
    setShownState(state);
    setOpen(!putAway);
    if (state !== 'waiting') setSaid(`${title}: ${statusText}`);
  }

  const noticeText = state === 'waiting' ? (error ?? problem) : null;
  const [shownNotice, setShownNotice] = useState(noticeText);
  if (shownNotice !== noticeText) {
    setShownNotice(noticeText);
    if (noticeText !== null) setSaid(noticeText);
  }

  // The pressed button leaves with its phase: the focus goes to the line that says what happened.
  const settled = useRef(state);
  useLayoutEffect(() => {
    if (settled.current === state) return;
    settled.current = state;
    const foot = footRef.current;
    if (foot === null || !foot.contains(document.activeElement)) return;
    foot.querySelector<HTMLElement>(`[data-phase="${state}"] [data-focus-here]`)?.focus({ preventScroll: true });
  }, [state]);

  const folded = { height: 0, opacity: 0, marginTop: 0 };
  const unfold = still
    ? { duration: 0 }
    : { ...motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } };

  return (
    <article className={styles.root} data-state={state} data-agent-plan="" aria-labelledby={titleId}>
      <header className={styles.header}>
        <div className={styles.headRow}>
          <span className={styles.mark}>
            <AnimatePresence initial={false}>
              <motion.span
                key={state}
                className={styles.glyph}
                initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.7 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, transition: still ? { duration: 0 } : motionX.swap.out }}
                transition={still ? { duration: 0 } : motionX.spring.expand}
              >
                <StatusGlyph state={state} />
              </motion.span>
            </AnimatePresence>
          </span>
          <div className={styles.headText}>
            <h3 id={titleId} className={styles.heading}>
              {title}
            </h3>
            {wasLine(old?.title, title)}
          </div>
          <span className={styles.kind}>{words.kinds[kind]}</span>
        </div>
      </header>

      <AnimatePresence initial={false}>
        {open ? (
          <motion.div
            key="facts"
            id={factsId}
            className={styles.collapse}
            initial={folded}
            animate={{ height: 'auto', opacity: 1, marginTop: task === '' ? 0 : TASK_PULL }}
            exit={folded}
            transition={unfold}
          >
            {task === '' && wasLine(old?.task, task) === null ? null : (
              <div className={styles.task}>
                {task === '' ? null : <p>{task}</p>}
                {wasLine(old?.task, task)}
              </div>
            )}
            <dl className={styles.facts}>
              <Fact icon={CalendarClock} label={words.when} was={wasLine(old?.when, when)}>
                {when}
                {next.length === 0 || putAway ? null : (
                  <ul className={styles.times} aria-label={words.next}>
                    {next.slice(0, TIMES).map((at) => (
                      <li key={at} className={styles.time}>
                        <time dateTime={new Date(at).toISOString()}>{timeText(at)}</time>
                      </li>
                    ))}
                  </ul>
                )}
              </Fact>
              {!hasTarget ? null : (
                <Fact icon={Eye} label={words.target} was={wasLine(oldTarget, target)}>
                  {target}
                </Fact>
              )}
              <Fact
                icon={BookOpen}
                label={words.readsLabel}
                was={wasLine(old && readsText(old.reads, oldTarget !== ''), readsText(reads, hasTarget))}
              >
                {readsText(reads, hasTarget)}
              </Fact>
              <Fact
                icon={BellRing}
                label={words.tells}
                was={wasLine(old && tellsText(old.tellWhen), tellsText(tellWhen))}
              >
                {tellsText(tellWhen)}
              </Fact>
              <Fact
                icon={CircleStop}
                label={words.stops}
                was={wasLine(old && stopsText(old.stopWhen), stopsText(stopWhen))}
              >
                {stopsText(stopWhen)}
              </Fact>
            </dl>
          </motion.div>
        ) : null}
      </AnimatePresence>

      <AutoHeight>
        <div ref={footRef} className={styles.foot}>
          <AnimatePresence initial={false} mode="popLayout">
            <Phase key={state} phase={state}>
              {noticeText === null ? null : (
                <p id={noticeId} className={styles.notice}>
                  <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
                  <span>{noticeText}</span>
                </p>
              )}
              {state === 'waiting' && note !== null ? (
                <p id={noteId} className={styles.note}>
                  {note}
                </p>
              ) : null}
              {state === 'waiting' ? (
                <div className={styles.answers}>
                  <Button
                    type="button"
                    variant="ghost"
                    loading={busy === 'not-now'}
                    disabled={busy === 'turn-on'}
                    onClick={onNotNow}
                  >
                    {words.notNow}
                  </Button>
                  {onChange === undefined ? null : (
                    <Button type="button" variant="secondary" disabled={busy !== null} onClick={onChange}>
                      {words.change}
                    </Button>
                  )}
                  <Button
                    type="button"
                    data-focus-here=""
                    loading={busy === 'turn-on'}
                    disabled={problem !== null || busy === 'not-now'}
                    aria-describedby={noticeText !== null ? noticeId : note !== null ? noteId : undefined}
                    onClick={onTurnOn}
                  >
                    {words.turnOn}
                  </Button>
                </div>
              ) : (
                <div className={styles.settled}>
                  <p className={styles.status} tabIndex={-1} data-focus-here="">
                    {statusText}
                  </p>
                  {putAway ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      aria-expanded={open}
                      aria-controls={open ? factsId : undefined}
                      onClick={() => setOpen(!open)}
                    >
                      {open ? words.hidePlan : words.showPlan}
                    </Button>
                  ) : null}
                  {state === 'on' && onOpen !== undefined ? (
                    <Button type="button" variant="secondary" size="sm" onClick={onOpen}>
                      {words.open}
                    </Button>
                  ) : null}
                  {state === 'discarded' && onUndo !== undefined ? (
                    <Button type="button" variant="secondary" size="sm" onClick={onUndo}>
                      {words.undo}
                    </Button>
                  ) : null}
                </div>
              )}
            </Phase>
          </AnimatePresence>
        </div>
      </AutoHeight>
      <span className={styles.srOnly} role="status" aria-live="polite">
        {said}
      </span>
    </article>
  );
}
