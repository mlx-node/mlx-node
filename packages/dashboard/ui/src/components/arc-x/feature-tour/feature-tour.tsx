import {
  AnimatePresence,
  animate,
  motion,
  useIsPresent,
  useMotionValue,
  useMotionValueEvent,
  useTransform,
  type AnimationPlaybackControls,
  type MotionValue,
  type TargetAndTransition,
} from 'motion/react';
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './feature-tour.module.css';

export interface FeatureTourStep {
  /** Stable key. */
  id: string;
  title: string;
  /** One or two sentences under the title. */
  description: string;
  /** Muted words after the title (the version the step came with). */
  meta?: string;
  /** The stage: a function of the loop time in ms (0 to `stepDuration`), or a still node. */
  demo: ReactNode | ((time: number) => ReactNode);
  /** The frame shown when motion is reduced. Default 60% of the loop. */
  posterTime?: number;
}

export interface FeatureTourProps {
  steps: readonly FeatureTourStep[];
  /**
   * Plays the steps one after another until the user picks one. Holds while hovered or while focus is inside (a
   * focused dot stays the current one), and pauses off screen. Default true.
   */
  autoPlay?: boolean;
  /** One loop of a step, ms. Default 6400. */
  stepDuration?: number;
  /** The name of the dot group. */
  dotsLabel: string;
  /** `Step {n} of {count}: {title}`. */
  dotLabel: (index: number, count: number, title: string) => string;
}

/** Every demo frame moves on this grid, ms. */
export const TOUR_TICK = 40;
const DEFAULT_STEP_DURATION = 6400;

/** The outgoing copy fades out fast; the new one fades in and rises 2px. All layers share one grid cell. */
const copyShown: TargetAndTransition = {
  opacity: 1,
  y: 0,
  transition: { duration: motionTokens.duration.fast, delay: 0.06, ease: [...motionTokens.ease.enter] },
};
const copyHidden: TargetAndTransition = {
  opacity: 0,
  y: 2,
  transition: {
    opacity: { duration: motionTokens.duration.instant, ease: [...motionTokens.ease.standard] },
    y: { duration: 0, delay: motionTokens.duration.instant },
  },
};
const still = { duration: 0 };
const copyShownStill: TargetAndTransition = { opacity: 1, y: 0, transition: still };
const copyHiddenStill: TargetAndTransition = { opacity: 0, y: 2, transition: still };

/** A stage layer reads the shared loop clock while it is the current step and freezes as it leaves. */
function DemoLayer(props: {
  demo: FeatureTourStep['demo'];
  clock: MotionValue<number>;
  poster: number;
  still: boolean;
}): ReactElement {
  const present = useIsPresent();
  const presentRef = useRef(present);
  const [time, setTime] = useState(0);
  useLayoutEffect(() => {
    presentRef.current = present;
  }, [present]);
  useMotionValueEvent(props.clock, 'change', (value) => {
    if (!presentRef.current || props.still) return;
    setTime(Math.floor(value / TOUR_TICK) * TOUR_TICK);
  });
  if (typeof props.demo !== 'function') return <>{props.demo}</>;
  return <>{props.demo(props.still ? props.poster : time)}</>;
}

/**
 * A short tour: a looping demo on a stage, step dots whose active dot widens and fills with one shared loop clock, and
 * the step's copy, crossfaded in one grid cell so the height never changes. Adapted from the Arc Pro block
 * ai-feature-launch. Reduced motion: no autoplay, a still frame of each demo.
 */
export function FeatureTour({
  steps,
  autoPlay = true,
  stepDuration = DEFAULT_STEP_DURATION,
  dotsLabel,
  dotLabel,
}: FeatureTourProps): ReactElement {
  const reduced = useStaticMotion();
  const rootRef = useRef<HTMLDivElement>(null);
  const dotRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const count = Math.max(1, steps.length);
  const [rawStep, setStep] = useState(0);
  const step = Math.min(count - 1, rawStep);
  const current = steps[step];
  const [autoplay, setAutoplay] = useState(autoPlay);
  const playing = autoplay && autoPlay && !reduced && count > 1;
  const [loop, setLoop] = useState(0);
  const clock = useMotionValue(0);
  const fill = useTransform(clock, (value) => Math.min(1, value / stepDuration));
  const controlsRef = useRef<AnimationPlaybackControls | null>(null);
  const visibleRef = useRef(true);
  const hoverRef = useRef(false);
  const focusRef = useRef(false);

  const go = useCallback(
    (index: number, fromUser: boolean) => {
      if (fromUser) setAutoplay(false);
      setStep((index + count) % count);
    },
    [count],
  );

  const onLoopEnd = useRef(() => {});
  useEffect(() => {
    onLoopEnd.current = () => {
      if (playing && !hoverRef.current && !focusRef.current) go(step + 1, false);
      else setLoop((value) => value + 1);
    };
  }, [go, playing, step]);

  // Each step, and each repeat of it, starts its demo at zero before paint, so a new layer never shows a stale frame.
  useLayoutEffect(() => {
    clock.jump(0);
  }, [clock, step, loop]);
  useEffect(() => {
    if (reduced) return;
    const controls = animate(clock, stepDuration, {
      duration: stepDuration / 1000,
      ease: 'linear',
      onComplete: () => onLoopEnd.current(),
    });
    controlsRef.current = controls;
    if (!visibleRef.current) controls.pause();
    return () => controls.stop();
  }, [clock, loop, reduced, step, stepDuration]);

  // The loop runs only while the tour is on screen.
  useEffect(() => {
    const node = rootRef.current;
    if (node === null || typeof IntersectionObserver === 'undefined') return;
    const observer = new IntersectionObserver(([entry]) => {
      const visible = entry?.isIntersecting ?? true;
      visibleRef.current = visible;
      if (visible) controlsRef.current?.play();
      else controlsRef.current?.pause();
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const onDotsKey = (event: KeyboardEvent<HTMLDivElement>): void => {
    const delta = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
    const target =
      event.key === 'Home' ? 0 : event.key === 'End' ? count - 1 : delta !== 0 ? (step + delta + count) % count : -1;
    if (target < 0) return;
    event.preventDefault();
    go(target, true);
    dotRefs.current[target]?.focus();
  };

  return (
    <div
      ref={rootRef}
      className={styles.root}
      onPointerEnter={() => {
        hoverRef.current = true;
      }}
      onPointerLeave={() => {
        hoverRef.current = false;
      }}
      onFocus={() => {
        focusRef.current = true;
      }}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) focusRef.current = false;
      }}
    >
      <div className={styles.stage}>
        <AnimatePresence initial={false}>
          <motion.div
            key={current?.id ?? 'empty'}
            className={styles.demoLayer}
            aria-hidden="true"
            initial={{ opacity: 0 }}
            animate={{
              opacity: 1,
              transition: reduced
                ? still
                : { duration: motionTokens.duration.fast, delay: 0.06, ease: [...motionTokens.ease.enter] },
            }}
            exit={{
              opacity: 0,
              transition: reduced
                ? still
                : { duration: motionTokens.duration.instant, ease: [...motionTokens.ease.standard] },
            }}
          >
            {current !== undefined ? (
              <DemoLayer
                demo={current.demo}
                clock={clock}
                poster={current.posterTime ?? stepDuration * 0.6}
                still={reduced}
              />
            ) : null}
          </motion.div>
        </AnimatePresence>
        {count > 1 ? (
          <div className={styles.dots} role="group" aria-label={dotsLabel} onKeyDown={onDotsKey}>
            {steps.map((item, index) => {
              const active = index === step;
              return (
                <button
                  key={item.id}
                  ref={(node) => {
                    dotRefs.current[index] = node;
                  }}
                  type="button"
                  className={styles.dot}
                  aria-label={dotLabel(index, count, item.title)}
                  aria-current={active ? 'step' : undefined}
                  tabIndex={active ? 0 : -1}
                  onClick={() => go(index, true)}
                >
                  <motion.span
                    className={styles.dotMark}
                    data-active={active || undefined}
                    initial={false}
                    animate={{ width: active ? 20 : 6 }}
                    transition={reduced ? still : motionX.spring.expand}
                  >
                    {active ? <motion.span className={styles.dotFill} style={{ scaleX: playing ? fill : 1 }} /> : null}
                  </motion.span>
                </button>
              );
            })}
          </div>
        ) : null}
      </div>

      <div className={styles.copyStack}>
        {steps.map((item, index) => {
          const active = index === step;
          return (
            <motion.div
              key={item.id}
              className={styles.copyLayer}
              data-active={active || undefined}
              aria-hidden={active ? undefined : true}
              inert={!active}
              initial={false}
              animate={active ? (reduced ? copyShownStill : copyShown) : reduced ? copyHiddenStill : copyHidden}
            >
              <h3 className={styles.title}>
                {item.title}
                {item.meta !== undefined ? <span className={styles.meta}>{item.meta}</span> : null}
              </h3>
              <p className={styles.description}>{item.description}</p>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
