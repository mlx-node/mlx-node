import { motion, type Transition } from 'motion/react';
import type { ReactElement } from 'react';

import { cn } from '../../../lib/cn';
import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './drawn-check.module.css';

export interface DrawnCheckProps {
  /** px. Default 32. */
  size?: number;
  className?: string;
}

/** A success mark that draws itself: the ring goes round, then the tick strokes through it. Decorative: say the outcome in words. */
export function DrawnCheck({ size = 32, className }: DrawnCheckProps): ReactElement {
  const still = useStaticMotion();
  const ring: Transition = still
    ? { duration: 0 }
    : { duration: motionTokens.duration.considered, ease: [...motionTokens.ease.enter] };
  const tick: Transition = still
    ? { duration: 0 }
    : {
        duration: motionTokens.duration.standard,
        ease: [...motionTokens.ease.enter],
        delay: motionTokens.duration.considered - motionTokens.duration.fast,
      };
  return (
    <svg
      className={cn(styles.root, className)}
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
    >
      <motion.circle
        cx={16}
        cy={16}
        r={14.75}
        stroke="currentColor"
        strokeWidth={1.5}
        transform="rotate(-90 16 16)"
        initial={still ? false : { pathLength: 0 }}
        animate={{ pathLength: 1 }}
        transition={ring}
      />
      <motion.path
        d="M10.5 16.25 14.25 20 21.5 12.25"
        stroke="currentColor"
        strokeWidth={2}
        strokeLinecap="round"
        strokeLinejoin="round"
        initial={still ? false : { pathLength: 0, pathSpacing: 1 }}
        animate={{ pathLength: 1, pathSpacing: 1 }}
        transition={tick}
      />
    </svg>
  );
}
