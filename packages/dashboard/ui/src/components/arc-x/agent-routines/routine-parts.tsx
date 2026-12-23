// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { animate, AnimatePresence, motion, useIsPresent, useMotionValue, type Variants } from 'motion/react';
import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent,
  type ReactElement,
  type ReactNode,
  type RefObject,
} from 'react';

import { cn } from '../../../lib/cn';
import { titleWhileCut } from '../../../lib/hover-title';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './agent-routines.module.css';

const easeOut = [...motionTokens.ease.standard] as [number, number, number, number];

/** Rows, groups and open parts grow and shrink on a spring; opacity starts a beat after the height. `custom` is static motion. */
export const grow: Variants = {
  gone: (still: boolean) => ({
    height: 0,
    opacity: 0,
    transition: still
      ? { duration: 0 }
      : { height: motionX.spring.reshape, opacity: { duration: motionTokens.duration.exit, ease: easeOut } },
  }),
  shown: (still: boolean) => ({
    height: 'auto',
    opacity: 1,
    transition: still
      ? { duration: 0 }
      : {
          height: motionX.spring.reshape,
          opacity: { duration: motionTokens.duration.standard, ease: easeOut, delay: motionTokens.stagger.item },
        },
  }),
};

/** Marks a box `data-moving` while its height animates: it clips only then, so a focus ring or an open list is whole at rest. */
export function useMovingClip<E extends HTMLElement>(): {
  ref: RefObject<E | null>;
  onAnimationStart: () => void;
  onAnimationComplete: () => void;
} {
  const ref = useRef<E>(null);
  return {
    ref,
    onAnimationStart: () => ref.current?.setAttribute('data-moving', ''),
    onAnimationComplete: () => ref.current?.removeAttribute('data-moving'),
  };
}

/** The whole text on hover, only while CSS cuts it. */
export function cutTitle(event: PointerEvent<HTMLElement>): void {
  titleWhileCut(event.currentTarget, event.currentTarget.textContent ?? '');
}

/** One small crossfade for a label that changes: the old one is out of the flow at once. The parent must be positioned. */
export function Fade(props: { swapKey: string; className?: string; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  return (
    <AnimatePresence mode="popLayout" initial={false}>
      <motion.span
        key={props.swapKey}
        className={props.className}
        initial={still ? false : { opacity: 0, y: motionX.swap.rise }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, transition: still ? { duration: 0 } : { ...motionX.swap.out, ease: easeOut } }}
        transition={still ? { duration: 0 } : { ...motionX.swap.in, ease: easeOut }}
      >
        {props.children}
      </motion.span>
    </AnimatePresence>
  );
}

/** Follows the width of its content on a spring, so the words after a chip slide instead of jumping. */
export function AutoWidth(props: { className?: string; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const inner = useRef<HTMLSpanElement>(null);
  const [width, setWidth] = useState<number | null>(null);
  useEffect(() => {
    const node = inner.current;
    if (node === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => setWidth(Math.ceil(node.getBoundingClientRect().width)));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return (
    <motion.span
      className={cn(styles.autoWidth, props.className)}
      initial={false}
      animate={width === null ? undefined : { width }}
      transition={still ? { duration: 0 } : motionX.spring.reshape}
    >
      <span ref={inner} className={styles.autoWidthInner}>
        {props.children}
      </span>
    </motion.span>
  );
}

/** Follows its content's height on a spring once it is on screen. At rest the height is the content's own. */
export function AutoHeight({ children }: { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const outer = useRef<HTMLDivElement>(null);
  const inner = useRef<HTMLDivElement>(null);
  const height = useMotionValue<number | 'auto'>('auto');
  useLayoutEffect(() => {
    const node = inner.current;
    if (node === null || typeof ResizeObserver === 'undefined') return;
    let last: number | null = null;
    let controls: ReturnType<typeof animate> | undefined;
    const settle = (): void => {
      height.jump('auto');
      outer.current?.removeAttribute('data-moving');
    };
    const observer = new ResizeObserver(() => {
      const next = node.offsetHeight;
      const from = last;
      last = next;
      if (from === null || from === next || still) return;
      controls?.stop();
      if (height.get() === 'auto') height.jump(from);
      outer.current?.setAttribute('data-moving', '');
      controls = animate(height, next, { ...motionX.spring.reshape, onComplete: settle });
    });
    observer.observe(node);
    return () => {
      observer.disconnect();
      controls?.stop();
      settle();
    };
  }, [height, still]);
  return (
    <motion.div ref={outer} className={styles.grow} style={{ height }}>
      <div ref={inner} className={styles.flow}>
        {children}
      </div>
    </motion.div>
  );
}

/** What is closing takes no more clicks and gives focus back to what had it before. */
function CollapseBody({ children }: { children: ReactNode }): ReactElement {
  const isPresent = useIsPresent();
  const box = useRef<HTMLDivElement>(null);
  const [opener] = useState(() => document.activeElement);
  useLayoutEffect(() => {
    if (isPresent) return;
    const hadFocus = box.current?.contains(document.activeElement) === true;
    box.current?.setAttribute('inert', '');
    if (hadFocus && opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true });
  }, [isPresent, opener]);
  return (
    <div ref={box} className={styles.flow}>
      <AutoHeight>{children}</AutoHeight>
    </div>
  );
}

/** Opens from no height to its content's height and back. Content that is open on the first render just shows. */
export function Collapse(props: { open: boolean; id?: string; className?: string; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const clip = useMovingClip<HTMLDivElement>();
  return (
    <AnimatePresence initial={false} custom={still}>
      {props.open ? (
        <motion.div
          key="collapse"
          {...clip}
          id={props.id}
          className={cn(styles.grow, props.className)}
          custom={still}
          variants={grow}
          initial="gone"
          animate="shown"
          exit="gone"
        >
          <CollapseBody>{props.children}</CollapseBody>
        </motion.div>
      ) : null}
    </AnimatePresence>
  );
}
