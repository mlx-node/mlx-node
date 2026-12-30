// Adapted from the Arc item checkbox (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { motion, type Transition, type Variants } from 'motion/react';
import type { ReactElement } from 'react';

import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './check-row.module.css';

export interface CheckRowProps {
  label: string;
  checked: boolean;
  disabled?: boolean;
  onCheckedChange: (checked: boolean) => void;
}

const { spring, duration, ease } = motionTokens;
const PRESS: Variants = {
  pressed: { scale: 0.95, transition: { duration: duration.instant, ease: [...ease.standard] } },
};
const NO_PRESS: Variants = { pressed: { scale: 1 } };

/** A box with its words: the whole row toggles it. Rows after each other read as one list. */
export function CheckRow({ label, checked, disabled = false, onCheckedChange }: CheckRowProps): ReactElement {
  const still = useStaticMotion();
  const fade: Transition = {
    duration: still || checked ? duration.instant : duration.fast,
    ease: [...ease.standard],
  };
  return (
    <motion.button
      type="button"
      role="checkbox"
      className={styles.row}
      aria-checked={checked}
      disabled={disabled}
      // Always a label: Motion looks only at the first render to see if a parent moves its children.
      whileTap="pressed"
      onClick={() => onCheckedChange(!checked)}
    >
      <motion.span
        className={styles.box}
        aria-hidden="true"
        variants={still || disabled ? NO_PRESS : PRESS}
        transition={spring.snappy}
      >
        <motion.span
          className={styles.fill}
          initial={false}
          animate={
            checked || still ? { opacity: checked ? 1 : 0, scale: 1 } : { opacity: 0, transitionEnd: { scale: 0.85 } }
          }
          transition={{ opacity: fade, scale: spring.snappy }}
        />
        <svg className={styles.mark} viewBox="0 0 18 18" fill="none">
          <motion.path
            d="M4.25 9.25 L7.25 12.25 L13.75 5.75"
            stroke="currentColor"
            strokeWidth={1.75}
            strokeLinecap="round"
            strokeLinejoin="round"
            initial={false}
            animate={
              checked || still
                ? { opacity: checked ? 1 : 0, pathLength: 1, pathSpacing: 1 }
                : { opacity: 0, pathSpacing: 1, transitionEnd: { pathLength: 0 } }
            }
            transition={{ opacity: fade, pathLength: spring.snappy }}
          />
        </svg>
      </motion.span>
      <span className={styles.label}>{label}</span>
    </motion.button>
  );
}
