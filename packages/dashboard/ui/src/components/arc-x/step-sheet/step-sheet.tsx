import { AnimatePresence, motion, type Variants } from 'motion/react';
import { useCallback, useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { Dialog, DialogContent } from '../../arc/dialog/dialog';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './step-sheet.module.css';

export interface StepSheetStep {
  id: string;
  title: string;
}

export interface StepSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description?: string;
  steps: readonly StepSheetStep[];
  /** The step shown, from 0. Steps before it are done. */
  step: number;
  /** The last step is done too (its check is drawn). */
  complete?: boolean;
  /** Name of the progress list. */
  progressLabel: string;
  /** `Step {n} of {count}`. */
  countLabel: (n: number, count: number) => string;
  /** The current step's content. */
  children: ReactNode;
  /** The buttons under the step. */
  actions: ReactNode;
  /** While true, Escape and a press outside do not close it. */
  busy?: boolean;
}

const exitFade = { duration: motionTokens.duration.instant, ease: [...motionTokens.ease.standard] } as const;
const enterFade = { duration: motionTokens.duration.standard, ease: [...motionTokens.ease.enter] } as const;

/** Steps slide 20 px in the direction of travel; the old one leaves the other way, faster. */
const stepVariants: Variants = {
  enter: (direction: number) => ({ opacity: 0, x: 20 * direction }),
  center: { opacity: 1, x: 0 },
  exit: (direction: number) => ({
    opacity: 0,
    x: -20 * direction,
    transition: { x: motionX.spring.reshape, opacity: exitFade },
  }),
};

function Marker({ index, done, still }: { index: number; done: boolean; still: boolean }): ReactElement {
  return (
    <span className={styles.marker} aria-hidden="true">
      <AnimatePresence initial={false}>
        {done ? (
          <motion.svg
            key="done"
            className={styles.glyph}
            viewBox="0 0 24 24"
            width={11}
            height={11}
            fill="none"
            stroke="currentColor"
            strokeWidth={2.6}
            strokeLinecap="round"
            strokeLinejoin="round"
            initial={still ? false : { opacity: 0, scale: 0.6 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={still ? undefined : { opacity: 0, scale: 0.6, transition: exitFade }}
            transition={still ? { duration: 0 } : motionX.spring.expand}
          >
            <motion.path
              d="M4 12.5 9 17.5 20 6.5"
              initial={still ? false : { pathLength: 0, pathSpacing: 1 }}
              animate={{ pathLength: 1, pathSpacing: 1 }}
              transition={still ? { duration: 0 } : { ...enterFade, duration: motionTokens.duration.considered }}
            />
          </motion.svg>
        ) : (
          <motion.span
            key="number"
            className={styles.glyph}
            initial={still ? false : { opacity: 0, scale: 0.6 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={still ? undefined : { opacity: 0, scale: 0.6, transition: exitFade }}
            transition={still ? { duration: 0 } : motionX.spring.expand}
          >
            {index + 1}
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  );
}

/**
 * A dialog that walks through a few steps: the progress list with numbered markers that turn into checks, the step
 * count, one step at a time that slides in the direction of travel while the body springs to its height, and the
 * caller's buttons under it. Adapted from Arc Pro `multi-step-form`.
 */
export function StepSheet(props: StepSheetProps): ReactElement {
  const still = useStaticMotion();
  const { step, steps } = props;
  const [shown, setShown] = useState(step);
  const [direction, setDirection] = useState(1);
  if (shown !== step) {
    setDirection(step > shown ? 1 : -1);
    setShown(step);
  }
  const [height, setHeight] = useState<number | 'auto'>('auto');
  const viewport = useRef<HTMLDivElement>(null);
  const legend = useRef<HTMLHeadingElement | null>(null);
  const moved = useRef(false);

  useEffect(() => {
    if (!moved.current) {
      moved.current = true;
      return;
    }
    const dialog = viewport.current?.closest('[role="dialog"]');
    if (dialog instanceof HTMLElement) dialog.scrollTop = 0;
    legend.current?.focus({ preventScroll: true });
  }, [step]);

  // The body follows the arriving step's height, so a taller or shorter step never jumps the buttons.
  const measure = useCallback((node: HTMLElement | null) => {
    if (node === null) return;
    const observer = new ResizeObserver(([entry]) =>
      setHeight(entry?.borderBoxSize?.[0]?.blockSize ?? node.offsetHeight),
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const clip = (on: boolean): void => {
    if (viewport.current !== null) viewport.current.dataset.resizing = String(on);
  };
  const current = steps[Math.min(Math.max(step, 0), steps.length - 1)];

  return (
    <Dialog
      open={props.open}
      onOpenChange={(next) => {
        if (!next && props.busy === true) return;
        props.onOpenChange(next);
      }}
    >
      <DialogContent
        title={props.title}
        description={props.description}
        className={styles.sheet}
        onEscapeKeyDown={(event) => {
          if (props.busy === true) event.preventDefault();
        }}
        onInteractOutside={(event) => {
          if (props.busy === true) event.preventDefault();
        }}
      >
        <nav className={styles.progress} aria-label={props.progressLabel}>
          <ol className={styles.list}>
            {steps.map((item, index) => {
              const done = index < step || (props.complete === true && index === step);
              return (
                <li
                  key={item.id}
                  className={styles.item}
                  data-state={done ? 'done' : index === step ? 'current' : 'next'}
                  aria-current={index === step ? 'step' : undefined}
                >
                  <Marker index={index} done={done} still={still} />
                  <span className={styles.label} data-label={item.title}>
                    {item.title}
                  </span>
                </li>
              );
            })}
          </ol>
          <span className={styles.count} aria-live="polite">
            {props.countLabel(step + 1, steps.length)}
          </span>
        </nav>
        <motion.div
          ref={viewport}
          className={styles.viewport}
          initial={false}
          animate={{ height }}
          transition={still ? { duration: 0 } : motionX.spring.reshape}
          onAnimationStart={() => clip(true)}
          onAnimationComplete={() => clip(false)}
        >
          <AnimatePresence initial={false} custom={direction}>
            {current === undefined ? null : (
              <motion.section
                ref={measure}
                key={current.id}
                className={styles.step}
                custom={direction}
                variants={stepVariants}
                initial={still ? false : 'enter'}
                animate="center"
                exit={still ? undefined : 'exit'}
                transition={still ? { duration: 0 } : { x: motionX.spring.reshape, opacity: enterFade }}
                aria-labelledby={`${current.id}-title`}
              >
                <h3
                  id={`${current.id}-title`}
                  ref={(node) => {
                    if (node !== null) legend.current = node;
                  }}
                  tabIndex={-1}
                  className={styles.stepTitle}
                >
                  {current.title}
                </h3>
                <div className={styles.content}>{props.children}</div>
              </motion.section>
            )}
          </AnimatePresence>
        </motion.div>
        <div className={styles.actions}>{props.actions}</div>
      </DialogContent>
    </Dialog>
  );
}
