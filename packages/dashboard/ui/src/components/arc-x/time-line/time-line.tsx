// Adapted from the Arc item timeline (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import type { UiTone } from '@mlx-node/genui/types';
import { motion, type Transition } from 'motion/react';
import type { ReactElement, ReactNode } from 'react';

import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { WayIcon } from '../way-icon/way-icon';
import { byWay, type Way } from '../way-icon/ways';
import styles from './time-line.module.css';

export interface TimeLineEvent {
  id: string;
  title: string;
  /** Any short text: "09:00", "Day 2". */
  time?: string;
  /** The color of the dot. It is not read aloud, so the title says what happened. */
  tone: UiTone;
  /** How somebody gets on from here: an icon in the dot, and a line of its own to the next event. */
  by?: Way;
  detail?: ReactNode;
  /** Under the detail. */
  parts?: ReactNode;
  /** Seconds until it comes in; undefined: it stands there. */
  delay?: number;
}

export interface TimeLineProps {
  events: readonly TimeLineEvent[];
}

/** A line opens from its top, so the dots of a walk keep their shape. */
const UNDRAWN = 'inset(0% 0% 100% 0%)';
const DRAWN = 'inset(0% 0% 0% 0%)';

/** Events in the given order: a dot each, a line between two, the time at the end of the title's line. */
export function TimeLine({ events }: TimeLineProps): ReactElement {
  const still = useStaticMotion();
  const enter = (spring: Transition, delay: number | undefined): Transition =>
    still ? { duration: motionTokens.duration.instant } : { ...spring, delay: delay ?? 0 };
  return (
    <ol className={styles.root}>
      {events.map((event, index) => {
        const next = events[index + 1];
        const comes = event.delay !== undefined;
        return (
          <li key={event.id} className={styles.event} data-tone={event.tone} data-by={event.by}>
            <motion.span
              className={styles.dot}
              {...(event.by === undefined ? { 'aria-hidden': true } : { role: 'img', 'aria-label': byWay(event.by) })}
              initial={comes ? (still ? { opacity: 0 } : { opacity: 0, scale: 0.7 }) : false}
              animate={{ opacity: 1, scale: 1 }}
              transition={enter(motionTokens.spring.snappy, event.delay)}
            >
              {event.by === undefined ? null : <WayIcon way={event.by} />}
            </motion.span>
            {next === undefined ? null : (
              <motion.span
                className={styles.line}
                data-to-way={next.by === undefined ? undefined : ''}
                aria-hidden="true"
                initial={next.delay !== undefined ? (still ? { opacity: 0 } : { clipPath: UNDRAWN }) : false}
                animate={{ opacity: 1, clipPath: DRAWN }}
                transition={enter(motionTokens.spring.smooth, next.delay)}
              />
            )}
            <motion.div
              className={styles.words}
              initial={
                comes
                  ? still
                    ? { opacity: 0 }
                    : { opacity: 0, y: motionX.reveal.rise, filter: `blur(${motionTokens.blur.soft}px)` }
                  : false
              }
              animate={{ opacity: 1, y: 0, filter: 'blur(0px)', transitionEnd: { filter: 'none' } }}
              transition={enter(motionTokens.spring.smooth, event.delay)}
            >
              <span className={styles.title}>{event.title}</span>
              {event.time === undefined ? null : <span className={styles.time}>{event.time}</span>}
              {event.detail === undefined ? null : <div className={styles.detail}>{event.detail}</div>}
              {event.parts === undefined ? null : <div className={styles.parts}>{event.parts}</div>}
            </motion.div>
          </li>
        );
      })}
    </ol>
  );
}
