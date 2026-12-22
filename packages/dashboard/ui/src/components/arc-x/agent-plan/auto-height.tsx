// Adapted from the Arc Pro component agent-plan (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { animate, type AnimationPlaybackControls } from 'motion/react';
import { useEffect, useRef, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './agent-plan.module.css';

export interface AutoHeightProps {
  children: ReactNode;
  className?: string;
}

/**
 * A box that springs to the height of what it holds, so new content never moves the page in one frame. It clips only
 * while it moves, and a change of width cuts straight to the new height.
 */
export function AutoHeight({ children, className }: AutoHeightProps): ReactElement {
  const still = useStaticMotion();
  const outer = useRef<HTMLDivElement>(null);
  const inner = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const box = outer.current;
    const content = inner.current;
    if (box === null || content === null || still || typeof ResizeObserver === 'undefined') return;
    let height = content.offsetHeight;
    let width = content.offsetWidth;
    let controls: AnimationPlaybackControls | undefined;
    const release = (): void => {
      controls = undefined;
      box.style.height = '';
      box.removeAttribute('data-moving');
    };
    const observer = new ResizeObserver(() => {
      const nextHeight = content.offsetHeight;
      const nextWidth = content.offsetWidth;
      const resized = nextWidth !== width;
      width = nextWidth;
      if (nextHeight === height) return;
      const from = controls === undefined ? height : box.getBoundingClientRect().height;
      height = nextHeight;
      controls?.stop();
      if (resized) {
        release();
        return;
      }
      box.style.height = `${from}px`;
      box.setAttribute('data-moving', '');
      controls = animate(box, { height: [from, nextHeight] }, { ...motionX.spring.expand, onComplete: release });
    });
    observer.observe(content);
    return () => {
      observer.disconnect();
      controls?.stop();
      release();
    };
  }, [still]);
  return (
    <div ref={outer} className={cn(styles.autoHeight, className)}>
      <div ref={inner} className={styles.autoHeightInner}>
        {children}
      </div>
    </div>
  );
}
