// Adapted from the Arc Pro component agent-status (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Hourglass, Pause, Play, Square } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent, type Transition } from 'motion/react';
import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
  type Ref,
} from 'react';

import { cn } from '../../../lib/cn';
import { errMessage } from '../../../lib/errors';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { WaitClock } from '../../wait-clock';
import { LiveLabel } from '../live-label/live-label';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './agent-status.module.css';

/**
 * running: work in flight, with a clock. waiting: work that is due and cannot start yet. paused: nothing starts until
 * a time or until the person resumes. problem: the person has to do something.
 */
export type AgentStatusState = 'running' | 'waiting' | 'paused' | 'problem';

export interface AgentStatusLine {
  state: AgentStatusState;
  /** The whole line in a few words: "Checking GPU prices", "Waits for power", "Paused until 14:00". */
  text: string;
  /** What it does right now, with `running`: "Reading shop.example". It rolls when it changes. */
  step?: string | null;
  /** The clock of `running` counts from here, epoch ms. */
  startedAt?: number | null;
}

/** May return a promise: the button is busy until it settles, and the line shows the message of an error. */
type Act = () => void | Promise<unknown>;

export interface AgentStatusProps {
  /** Null when there is nothing to say: the line leaves and takes no room. */
  status: AgentStatusLine | null;
  /** The line's name for a screen reader. Default "Status". */
  label?: string;
  /** A mark of at most 14px inside the ring while it runs. Default: a dot. */
  mark?: ReactNode;
  /** Makes the text a button, for what the line is about (the run on the Activity page). */
  onOpen?: () => void;
  /** Shows Stop while it runs. */
  onStop?: Act;
  /** Shows Resume while it is paused. */
  onResume?: Act;
  /** One button of `waiting` and `problem`: "Load a model". */
  action?: { label: string; onAct: Act };
  className?: string;
}

const INSTANT: Transition = { duration: 0 };
const ROLL = 12;

const enterEase = [...motionTokens.ease.enter] as [number, number, number, number];

/** The ring: an arc turns while it runs and rests while it waits or is paused; a problem closes the ring in red. */
function Orb({ state, mark, still }: { state: AgentStatusState; mark: ReactNode; still: boolean }): ReactElement {
  const isClosed = state === 'problem';
  let glyph: ReactNode;
  if (state === 'running') glyph = mark ?? <span className={styles.dot} />;
  else if (state === 'waiting') glyph = <Hourglass size={12} strokeWidth={1.75} />;
  else if (state === 'paused') glyph = <Pause size={12} strokeWidth={1.75} />;
  else
    glyph = (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
        <motion.path
          className={styles.stroke}
          d="M12 6.5v6.5M12 17.25v.01"
          initial={still ? false : { pathLength: 0, pathSpacing: 1 }}
          animate={{ pathLength: 1, pathSpacing: 1 }}
          transition={still ? INSTANT : { duration: motionTokens.duration.standard, ease: enterEase }}
        />
      </svg>
    );
  return (
    <span className={styles.orb} data-state={state} aria-hidden="true">
      <svg className={styles.ring} viewBox="0 0 24 24" fill="none">
        <circle className={styles.track} cx="12" cy="12" r="10.75" />
        <g className={styles.spinner}>
          <circle className={styles.arc} cx="12" cy="12" r="10.75" pathLength={100} strokeDasharray="24 76" />
        </g>
        <motion.circle
          className={styles.closed}
          cx="12"
          cy="12"
          r="10.75"
          initial={false}
          animate={{ pathLength: isClosed ? 1 : 0, opacity: isClosed ? 1 : 0 }}
          transition={
            still
              ? INSTANT
              : {
                  pathLength: { duration: motionTokens.duration.considered, ease: enterEase },
                  opacity: { duration: motionTokens.duration.instant },
                }
          }
        />
      </svg>
      <AnimatePresence initial={false}>
        <motion.span
          key={state}
          className={styles.glyph}
          initial={still ? false : { opacity: 0, scale: 0.7 }}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: 0.7, transition: still ? INSTANT : motionX.swap.out }}
          transition={still ? INSTANT : motionX.spring.expand}
        >
          {glyph}
        </motion.span>
      </AnimatePresence>
    </span>
  );
}

/** One text in one slot: the new one rolls in from below while the old one leaves upward. */
function Roll({
  id,
  still,
  className,
  children,
}: {
  id: string;
  still: boolean;
  className?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <span className={cn(styles.roll, className)}>
      <AnimatePresence mode="popLayout" initial={false}>
        <RollItem key={id} still={still}>
          {children}
        </RollItem>
      </AnimatePresence>
    </span>
  );
}

function RollItem({
  still,
  children,
  ref,
}: {
  still: boolean;
  children: ReactNode;
  ref?: Ref<HTMLSpanElement>;
}): ReactElement {
  const present = useIsPresent();
  return (
    <motion.span
      ref={ref}
      className={styles.rollItem}
      aria-hidden={present ? undefined : true}
      initial={still ? false : { opacity: 0, y: ROLL }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: still ? 0 : -ROLL, transition: still ? INSTANT : motionX.swap.in }}
      transition={still ? INSTANT : motionX.reveal}
    >
      {children}
    </motion.span>
  );
}

/** A control that can go away. When it held the focus, the line takes it, so the focus never falls to the page. */
function Leaving({
  still,
  onLeave,
  children,
  ref,
}: {
  still: boolean;
  onLeave: () => void;
  children: ReactNode;
  ref?: Ref<HTMLSpanElement>;
}): ReactElement {
  const present = useIsPresent();
  const own = useRef<HTMLSpanElement>(null);
  // AnimatePresence measures the item it takes out of the row through this ref.
  useImperativeHandle(ref, () => own.current!, []);
  useLayoutEffect(() => {
    if (!present && own.current?.contains(document.activeElement) === true) onLeave();
  }, [present, onLeave]);
  return (
    <motion.span
      ref={own}
      className={styles.action}
      data-leaving={present ? undefined : ''}
      initial={still ? false : { opacity: 0 }}
      animate={{ opacity: 1, transition: still ? INSTANT : motionX.swap.in }}
      exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
    >
      {children}
    </motion.span>
  );
}

interface Control {
  key: string;
  label: string;
  icon: ReactNode;
  accent: boolean;
  act: Act;
}

function controlOf(state: AgentStatusState, props: AgentStatusProps): Control | null {
  const { onStop, onResume, action } = props;
  if (state === 'running')
    return onStop === undefined
      ? null
      : {
          key: 'stop',
          label: 'Stop',
          icon: <Square size={12} strokeWidth={2} aria-hidden="true" />,
          accent: false,
          act: onStop,
        };
  if (state === 'paused')
    return onResume === undefined
      ? null
      : {
          key: 'resume',
          label: 'Resume',
          icon: <Play size={12} strokeWidth={2} aria-hidden="true" />,
          accent: true,
          act: onResume,
        };
  if (action === undefined) return null;
  return { key: `act:${action.label}`, label: action.label, icon: null, accent: true, act: action.onAct };
}

function Pill({
  status,
  props,
  still,
  onLeave,
}: {
  status: AgentStatusLine;
  props: AgentStatusProps;
  still: boolean;
  onLeave: () => void;
}): ReactElement {
  const { state, text } = status;
  const row = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const line = `${state}:${text}`;
  /** The button that is at work, and the error it ended with on this line. */
  const [busy, setBusy] = useState<string | null>(null);
  const [failed, setFailed] = useState<{ line: string; text: string } | null>(null);

  // The row takes its natural width inside the room there is; the pill around it springs to that width.
  useLayoutEffect(() => {
    const node = row.current;
    if (node === null) return;
    const read = (): void => setWidth(Math.ceil(node.getBoundingClientRect().width));
    read();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(read);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const press = (control: Control): void => {
    if (busy === control.key) return;
    setFailed(null);
    setBusy(control.key);
    Promise.resolve()
      .then(control.act)
      .then(
        () => setBusy(null),
        (error: unknown) => {
          setBusy(null);
          setFailed({ line, text: errMessage(error) });
        },
      );
  };

  const control = controlOf(state, props);
  const error = failed !== null && failed.line === line ? failed.text : null;
  const isRunning = state === 'running';
  const step = isRunning ? (status.step ?? null) : null;
  const words = (
    <>
      <Orb state={state} mark={props.mark} still={still} />
      <span className={styles.said}>
        <Roll id={line} still={still} className={styles.text}>
          {isRunning && step === null ? (
            <LiveLabel active className={styles.live}>
              {text}
            </LiveLabel>
          ) : (
            <span className={styles.words} title={text}>
              {text}
            </span>
          )}
        </Roll>
        {error !== null ? (
          <span className={styles.error} role="alert">
            {error}
          </span>
        ) : step !== null ? (
          <Roll id={step} still={still} className={styles.step}>
            <LiveLabel active className={styles.live}>
              {step}
            </LiveLabel>
          </Roll>
        ) : null}
      </span>
      {isRunning && status.startedAt !== undefined && status.startedAt !== null ? (
        <span className={styles.clock}>
          <WaitClock since={status.startedAt} />
        </span>
      ) : null}
    </>
  );

  return (
    <motion.div
      className={styles.pill}
      data-state={state}
      initial={false}
      animate={{ width: still || width === 0 ? 'fit-content' : width }}
      transition={still ? INSTANT : motionX.spring.expand}
    >
      <div ref={row} className={styles.row}>
        {props.onOpen === undefined ? (
          <span className={styles.head}>{words}</span>
        ) : (
          <button type="button" className={cn(styles.head, styles.open)} onClick={props.onOpen}>
            {words}
          </button>
        )}
        <AnimatePresence mode="popLayout" initial={false}>
          {control === null ? null : (
            <Leaving key={control.key} still={still} onLeave={onLeave}>
              <Button
                type="button"
                size="sm"
                variant={control.accent ? 'primary' : 'secondary'}
                className={styles.button}
                loading={busy === control.key}
                onClick={() => press(control)}
              >
                {control.icon}
                {control.label}
              </Button>
            </Leaving>
          )}
        </AnimatePresence>
      </div>
    </motion.div>
  );
}

/**
 * The one line that says what the agent does now: a ring, the words, the step, a clock and one button. The pill is as
 * wide as its words and never wider than its place. It is gone while there is nothing to say.
 */
export function AgentStatus(props: AgentStatusProps): ReactElement {
  const { status, label = 'Status', className } = props;
  const still = useStaticMotion();
  const root = useRef<HTMLDivElement>(null);
  const takeFocus = useCallback(() => root.current?.focus({ preventScroll: true }), []);
  // A step changes every few seconds, so only the line itself is read out.
  const [spoken, setSpoken] = useState('');
  const text = status?.text ?? '';
  useEffect(() => setSpoken(text), [text]);
  return (
    <div ref={root} className={cn(styles.root, className)} role="group" aria-label={label} tabIndex={-1}>
      <AnimatePresence initial={false}>
        {status === null ? null : (
          <Line key="line" still={still} onLeave={takeFocus}>
            <Pill status={status} props={props} still={still} onLeave={takeFocus} />
          </Line>
        )}
      </AnimatePresence>
      <span className={styles.srOnly} role="status">
        {spoken}
      </span>
    </div>
  );
}

function Line({
  still,
  onLeave,
  children,
}: {
  still: boolean;
  onLeave: () => void;
  children: ReactNode;
}): ReactElement {
  const present = useIsPresent();
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!present && ref.current?.contains(document.activeElement) === true) onLeave();
  }, [present, onLeave]);
  return (
    <motion.div
      ref={ref}
      className={styles.line}
      inert={!present}
      initial={still ? false : { height: 0, opacity: 0 }}
      animate={{ height: 'auto', opacity: 1 }}
      exit={{ height: 0, opacity: 0 }}
      transition={still ? INSTANT : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } }}
    >
      {children}
    </motion.div>
  );
}
