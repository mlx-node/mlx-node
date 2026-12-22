// Adapted from the Arc item accordion (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { ChevronDown } from 'lucide-react';
import { motion, type Variants } from 'motion/react';
import { useId, useState, type ReactElement, type ReactNode } from 'react';

import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import { useOwnHeight } from '../stage-swap/use-own-height';
import styles from './details-row.module.css';

export interface DetailsRowProps {
  label: string;
  /** The first look only; then the row keeps its own state. */
  defaultOpen: boolean;
  onOpenChange?: (open: boolean) => void;
  /** Drawn from the first opening on. */
  children: ReactNode;
}

const { spring, duration, ease } = motionTokens;

const PANEL: Variants = {
  open: {
    height: 'auto',
    opacity: 1,
    visibility: 'visible',
    transition: { height: spring.smooth, opacity: { duration: duration.standard, ease: [...ease.enter] } },
  },
  closed: {
    height: 0,
    opacity: 0,
    transition: { height: spring.smooth, opacity: { duration: duration.fast, ease: [...ease.standard] } },
    transitionEnd: { visibility: 'hidden' },
  },
};

const INSIDE: Variants = {
  open: {
    y: 0,
    filter: 'blur(0px)',
    transition: { y: spring.smooth, filter: { duration: duration.standard, ease: [...ease.enter] } },
    transitionEnd: { filter: 'none' },
  },
  closed: {
    y: -6,
    filter: `blur(${motionTokens.blur.subtle}px)`,
    transition: { duration: duration.fast, ease: [...ease.standard] },
  },
};

const FADE = { height: { duration: 0 }, opacity: { duration: duration.instant } };
const PANEL_STILL: Variants = {
  open: { height: 'auto', opacity: 1, visibility: 'visible', transition: FADE },
  closed: { height: 0, opacity: 0, transition: FADE, transitionEnd: { visibility: 'hidden' } },
};
const INSIDE_STILL: Variants = { open: { y: 0, filter: 'none' }, closed: { y: 0, filter: 'none' } };

/** A line that opens parts under it. */
export function DetailsRow({ label, defaultOpen, onOpenChange, children }: DetailsRowProps): ReactElement {
  const still = useStaticMotion();
  const buttonId = useId();
  const panelId = useId();
  const ownHeight = useOwnHeight();
  const [open, setOpen] = useState(defaultOpen);
  const [drawn, setDrawn] = useState(defaultOpen);
  const state = open ? 'open' : 'closed';
  return (
    <div className={styles.root} data-state={state}>
      <button
        id={buttonId}
        type="button"
        className={styles.row}
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => {
          setOpen(!open);
          setDrawn(true);
          onOpenChange?.(!open);
        }}
      >
        <span className={styles.label}>{label}</span>
        <motion.span
          className={styles.mark}
          aria-hidden="true"
          initial={false}
          animate={{ rotate: open ? 180 : 0 }}
          transition={still ? { duration: 0 } : spring.snappy}
        >
          <ChevronDown size={18} strokeWidth={1.75} />
        </motion.span>
      </button>
      <motion.div
        {...ownHeight}
        id={panelId}
        role="region"
        aria-labelledby={buttonId}
        className={styles.panel}
        inert={!open}
        initial={false}
        animate={state}
        variants={still ? PANEL_STILL : PANEL}
      >
        <motion.div className={styles.inside} variants={still ? INSIDE_STILL : INSIDE}>
          {drawn ? children : null}
        </motion.div>
      </motion.div>
    </div>
  );
}
