import { MapPin } from 'lucide-react';
import { animate, AnimatePresence, motion, useIsPresent } from 'motion/react';
import { useCallback, useLayoutEffect, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { Badge } from '../../arc/badge/badge';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { useOwnHeight } from '../stage-swap/use-own-height';
import { WayIcon } from '../way-icon/way-icon';
import { byWay } from '../way-icon/ways';
import styles from './stop-card.module.css';
import type { RouteStop } from './types';

export interface StopCardProps {
  stop: RouteStop;
  id: string;
  labelledBy: string;
  /** The parts of the stop. */
  children: ReactNode;
  onOpenMaps: (find: string) => void;
}

const { duration, ease, spring } = motionTokens;
const { swap } = motionX.route;

/** What there is to know about one stop. The words change in their place, and the height goes with them. */
export function StopCard(props: StopCardProps): ReactElement {
  const { stop } = props;
  const still = useStaticMotion();
  const own = useOwnHeight();
  const box = own.ref;
  const face = useRef<HTMLElement | null>(null);
  const before = useRef<{ id: string; node: HTMLElement } | null>(null);
  const hold = useCallback((node: HTMLElement | null) => {
    if (node !== null) face.current = node;
  }, []);
  // The first face stands there; only the ones after it come in.
  const [view, setView] = useState({ id: stop.id, comes: false });
  if (view.id !== stop.id) setView({ id: stop.id, comes: true });

  useLayoutEffect(() => {
    const old = before.current;
    const node = face.current;
    const outer = box.current;
    if (node === null || outer === null) return;
    before.current = { id: stop.id, node };
    if (old === null || old.id === stop.id || still || !old.node.isConnected) return;
    const from = outer.style.height === '' ? old.node.offsetHeight : outer.offsetHeight;
    const to = node.offsetHeight;
    const settle = (): void => {
      outer.style.height = '';
      outer.style.overflow = '';
      own.onAnimationComplete();
    };
    if (from === to) {
      settle();
      return;
    }
    own.onAnimationStart();
    // Now, not in the first frame of the motion: the page paints before it.
    outer.style.height = `${String(from)}px`;
    outer.style.overflow = 'clip';
    // On numbers: a motion of the element itself writes its height once more after it was stopped.
    const run = animate(from, to, {
      ...spring.smooth,
      onUpdate: (height) => {
        outer.style.height = `${String(height)}px`;
      },
      onComplete: settle,
    });
    return () => run.stop();
  }, [stop.id, still, box, own]);

  const blurred = `blur(${String(swap.blur)}px)`;
  return (
    <div id={props.id} className={styles.card} role="tabpanel" aria-labelledby={props.labelledBy}>
      <div ref={box} className={styles.sizer}>
        <AnimatePresence mode="popLayout">
          <motion.div
            key={stop.id}
            ref={hold}
            initial={!view.comes ? false : still ? { opacity: 0 } : { opacity: 0, filter: blurred }}
            animate={{ opacity: 1, filter: 'blur(0px)', transitionEnd: { filter: 'none' } }}
            exit={
              still
                ? { opacity: 0, transition: { duration: 0 } }
                : { opacity: 0, filter: blurred, transition: { duration: swap.out } }
            }
            transition={{ duration: still ? duration.instant : swap.in, ease: ease.enter }}
          >
            <Face stop={stop} onOpenMaps={props.onOpenMaps}>
              {props.children}
            </Face>
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  );
}

/** A badge does not wrap: a longer time is a line under the name. */
const MOST_COLUMNS = 20;

/** The width of words in narrow letters: a Chinese one is two wide. */
function columnsOf(text: string): number {
  return Array.from(text).reduce((sum, letter) => sum + ((letter.codePointAt(0) ?? 0) > 0x2e80 ? 2 : 1), 0);
}

function Face(props: { stop: RouteStop; children: ReactNode; onOpenMaps: (find: string) => void }): ReactElement {
  const { name, time, way, leg, tone, find } = props.stop;
  const present = useIsPresent();
  const by = way === undefined ? undefined : byWay(way);
  return (
    <div className={styles.face} inert={!present}>
      <div className={styles.head}>
        <span className={styles.name}>{name}</span>
        {time === undefined ? null : columnsOf(time) > MOST_COLUMNS ? (
          <span className={styles.longTime}>{time}</span>
        ) : (
          <Badge tone={tone} className={styles.time}>
            {time}
          </Badge>
        )}
        {leg === undefined && by === undefined ? null : (
          <span className={styles.way}>
            {way === undefined ? null : <WayIcon way={way} />}
            {leg === undefined || by === undefined ? null : <span className={styles.srOnly}>{`${by}, `}</span>}
            <span>{leg ?? by}</span>
          </span>
        )}
      </div>
      {props.children}
      <Button variant="ghost" size="sm" className={styles.open} onClick={() => props.onOpenMaps(find)}>
        <MapPin size={14} strokeWidth={1.75} aria-hidden="true" />
        {CHAT.genui.openInMaps}
      </Button>
    </div>
  );
}
