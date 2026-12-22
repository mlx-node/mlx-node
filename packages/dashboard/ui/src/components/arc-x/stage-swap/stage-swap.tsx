import { AnimatePresence, motion, type Transition, type Variants } from 'motion/react';
import { useCallback, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './stage-swap.module.css';
import { OWN_HEIGHT } from './use-own-height';

export interface StageSwapProps {
  /** The stage shown. A new value slides the new stage in. */
  stage: string;
  /** Where the stage sits in its flow: a later one arrives from the right, an earlier one from the left. */
  order: number;
  children: ReactNode;
  className?: string;
}

/** px a stage travels. */
const TRAVEL = 24;

const paneVariants: Variants = {
  enter: (direction: number) => ({
    opacity: 0,
    x: TRAVEL * direction,
    filter: `blur(${motionTokens.blur.soft}px)`,
  }),
  center: { opacity: 1, x: 0, filter: 'blur(0px)' },
  exit: (direction: number) => ({
    opacity: 0,
    x: -TRAVEL * direction,
    filter: `blur(${motionTokens.blur.soft}px)`,
    pointerEvents: 'none',
    transition: { duration: motionTokens.duration.exit, ease: [...motionTokens.ease.standard] },
  }),
};

/**
 * One stage of a short flow at a time, in a dialog or a card. A new stage slides in from the side it comes from with a
 * soft blur while the old one leaves the other way, and the box springs to the new stage's height. Reduced motion
 * swaps in place.
 */
export function StageSwap({ stage, order, children, className }: StageSwapProps): ReactElement {
  const still = useStaticMotion();
  const [track, setTrack] = useState({ stage, order, direction: 1 });
  if (track.stage !== stage) setTrack({ stage, order, direction: order >= track.order ? 1 : -1 });
  const [box, setBox] = useState<{ height: number | 'auto'; direct: boolean }>({ height: 'auto', direct: false });
  const viewport = useRef<HTMLDivElement>(null);

  // The box follows the arriving stage, so a taller or shorter stage never jumps what sits under it.
  const measure = useCallback((node: HTMLDivElement | null) => {
    if (node === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => {
      const direct = node.querySelector(`[${OWN_HEIGHT}]`) !== null;
      viewport.current?.toggleAttribute('data-direct', direct);
      setBox({ height: entry?.borderBoxSize?.[0]?.blockSize ?? node.offsetHeight, direct });
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const clip = (on: boolean): void => {
    viewport.current?.toggleAttribute('data-resizing', on);
  };

  const enter: Transition = still
    ? { duration: 0 }
    : {
        x: motionTokens.spring.smooth,
        opacity: { duration: motionTokens.duration.standard, ease: [...motionTokens.ease.enter] },
        filter: { duration: motionTokens.duration.standard, ease: [...motionTokens.ease.enter] },
      };

  return (
    <motion.div
      ref={viewport}
      className={cn(styles.viewport, className)}
      initial={false}
      animate={{ height: box.height }}
      transition={still || box.direct ? { duration: 0 } : motionTokens.spring.smooth}
      onAnimationStart={() => clip(true)}
      onAnimationComplete={() => clip(false)}
    >
      <AnimatePresence initial={false} custom={track.direction}>
        <motion.div
          ref={measure}
          key={stage}
          className={styles.pane}
          custom={track.direction}
          variants={paneVariants}
          initial={still ? false : 'enter'}
          animate="center"
          exit={still ? undefined : 'exit'}
          transition={enter}
        >
          {children}
        </motion.div>
      </AnimatePresence>
    </motion.div>
  );
}
