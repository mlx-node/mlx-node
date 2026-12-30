// Adapted from the Arc item onboarding-checklist (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { motion, type Transition } from 'motion/react';
import { type ReactElement, type ReactNode, useState } from 'react';

import { cn } from '../../../lib/cn';
import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './check-steps.module.css';

/** done: checked off. current: the one to do now. todo: after it. */
export type CheckStepState = 'done' | 'current' | 'todo';

export interface CheckStep {
  id: string;
  title: ReactNode;
  /** One line under the title. */
  sub?: ReactNode;
  state: CheckStepState;
  /** Drawn under the sub; it hears when its step checks, to check a mark of its own at the same moment. */
  extra?: (mark: { checked: boolean; delay: number }) => ReactNode;
}

export interface CheckStepsProps {
  /** The list's accessible name. */
  label: string;
  steps: readonly CheckStep[];
  /** Said right after the title of a done step, for a screen reader only: ", done". */
  doneLabel: string;
  className?: string;
}

/** Seconds between two steps that check at once, and between a fill and its tick. */
const STEP = motionTokens.duration.instant / 2;

function stateKey(steps: readonly CheckStep[]): string {
  return steps.map((step) => step.state).join(' ');
}

/**
 * A vertical checklist the app checks off as it sees each step done; the person never ticks it. A done step's dot fills
 * from the centre and draws its tick, and steps done at once check in order.
 */
export function CheckSteps({ label, steps, doneLabel, className }: CheckStepsProps): ReactElement {
  const key = stateKey(steps);
  const [seen, setSeen] = useState({ key, delays: steps.map(() => 0) });
  if (seen.key !== key) {
    const before = seen.key.split(' ');
    let rank = 0;
    const delays = steps.map((step, index) => {
      if (step.state !== 'done' || before[index] === 'done') return 0;
      rank += 1;
      return (rank - 1) * STEP;
    });
    setSeen({ key, delays });
  }
  return (
    <ol className={cn(styles.root, className)} aria-label={label}>
      {steps.map((step, index) => {
        const done = step.state === 'done';
        const delay = seen.delays[index] ?? 0;
        return (
          <li
            key={step.id}
            className={styles.step}
            data-state={step.state}
            aria-current={step.state === 'current' ? 'step' : undefined}
          >
            <span className={styles.dot} aria-hidden="true">
              <span className={styles.numeral}>{index + 1}</span>
              <CheckMark checked={done} delay={delay} tone="success" />
            </span>
            <span className={styles.body}>
              <span className={styles.title}>
                {step.title}
                {done ? <span className={styles.srOnly}>{doneLabel}</span> : null}
              </span>
              {step.sub === undefined ? null : <span className={styles.sub}>{step.sub}</span>}
              {step.extra?.({ checked: done, delay })}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

export interface CheckMarkProps {
  checked: boolean;
  /** Seconds before it starts to check. */
  delay?: number;
  /** success: a done step. control: a box drawn checked, like a switch that is on. */
  tone: 'success' | 'control';
}

/**
 * A fill and a tick laid over its parent, in the parent's shape. Checking grows the fill from the centre, then the tick
 * draws; unchecking fades both. Decorative.
 */
export function CheckMark({ checked, delay = 0, tone }: CheckMarkProps): ReactElement {
  const still = useStaticMotion();
  const fade: Transition = { duration: motionTokens.duration.instant, ease: [...motionTokens.ease.standard] };
  const fill: Transition = still
    ? fade
    : checked
      ? { duration: motionTokens.duration.fast, ease: [...motionTokens.ease.standard], delay }
      : fade;
  const tick: Transition = still
    ? fade
    : checked
      ? {
          pathLength: {
            duration: motionTokens.duration.standard,
            ease: [...motionTokens.ease.enter],
            delay: delay + STEP,
          },
          opacity: { duration: 0, delay: delay + STEP },
        }
      : fade;
  return (
    <span className={styles.mark} data-tone={tone} aria-hidden="true">
      <motion.span
        className={styles.fill}
        initial={false}
        animate={{ scale: checked || still ? 1 : 0.6, opacity: checked ? 1 : 0 }}
        transition={fill}
      />
      <svg className={styles.tick} viewBox="0 0 20 20" fill="none">
        <motion.path
          d="M6.25 10.25 8.75 12.75 13.75 7.5"
          stroke="currentColor"
          strokeWidth={1.75}
          strokeLinecap="round"
          strokeLinejoin="round"
          initial={false}
          animate={{ pathLength: checked || still ? 1 : 0, pathSpacing: 1, opacity: checked ? 1 : 0 }}
          transition={tick}
        />
      </svg>
    </span>
  );
}
