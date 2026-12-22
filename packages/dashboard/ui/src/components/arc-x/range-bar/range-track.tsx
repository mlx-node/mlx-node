import { motion } from 'motion/react';
import type { ReactElement, ReactNode } from 'react';

import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './range-bar.module.css';

export interface RangeTrackProps {
  /** The ends of the band, as shares of the track. */
  from: number;
  to: number;
  /** The share the band grows from when it comes; undefined: it stands there. */
  origin?: number;
  /** Marks on the track. */
  children?: ReactNode;
}

/** The track of a range and its band in `--c`. The band is never narrower than `--band-least`, and stays in the track. */
export function RangeTrack({ from, to, origin, children }: RangeTrackProps): ReactElement {
  const still = useStaticMotion();
  return (
    <div className={styles.track}>
      <motion.div
        className={styles.band}
        initial={still || origin === undefined ? false : { '--from': origin, '--to': origin }}
        animate={{ '--from': from, '--to': to }}
        transition={still ? { duration: 0 } : motionX.spring.reshape}
      />
      {children}
    </div>
  );
}
